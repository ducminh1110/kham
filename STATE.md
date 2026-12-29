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


## Update 2026-12-26 late evening
- R-0051 VOID (benchmark answers inside a skills repo); m2decon.py provenance filter + m2audit.py source audit on
  every run. Clean big store (45,612 tiles) scores lower than the 12k store: tile count is not the bottleneck.
- Scoring is now deterministic (--evals 120000, budget 30): repeat runs identical.
- M2 default: retr "-300 --assert_forms 1 --evals 120000 --tile_pick hybrid", budget 30.
  Dev: HE+ 10/85 (11.8%), MBPP+ 43/183 (23.5%). Targets 25.6 / 47.9. Owner stretch aim: HE+ > 90% by 2027-01-02.
- Current layer: task understanding (D-014).

## Update 2026-12-26 night (R-0058…R-0062)
- Oracle analyses: the picker already gets every task the tile store can solve (HE 10, MBPP 42 on dev, whole store).
  R0 tile layer is at its ceiling (~HE+ 12%, MBPP+ 24%). Composition, bigger stores, Rosetta, 3× budget: flat.
- D-016: next layer is an R2 generator (small non-transformer, from scratch, licensed Python with docstrings,
  one GPU session, ≤ 20% compute) whose samples KHẢM filters and ranks. Data: decontaminated functions from the
  harvested corpora (m2decon.py).

## Update 2026-12-27 early morning (R-0063…R-0066, D-016, D-017)
- D-016 KHAM-R2 generator (minGRU 30.4M, no attention) trained 2 h on Colab T4: samples add nothing (R-0065); parked.
- D-017 (owner allowed distillation): teacher deepseek-v4.1-flash (MIT, open weights) via the owner's router, thinking
  off. Library-docstring tasks: 919 tiles, net 0 (R-0066). Now running m2invent.py: invented exercise-style tasks over
  135 topics, decontaminated, each kept only if its own 3 asserts pass in the sandbox (~2.7 tiles/s).
- Dev best: HE+ 11/85, MBPP+ 43–44/183. Next: build tiles from corpus_invent, merge, score, audit.

## Update 2026-12-27 evening (R-0099…R-0108, D-020, D-021)
- Best dev: **HE+ 21/85 (bar 22), MBPP+ 66/183 (bar 88)**, store di10 (54,082 tiles). Selfval 122/400.
- Gains come only from verified teacher tiles, mostly gap-targeted (exercises seeded by selftrain failures).
- D-020: minGRU generator paused (s3–s7 added nothing). D-021: owner relaxed training time, GPU, learned representations.
- Refuted today: single-edit repair (R-0102), simple guided search (R-0104), learned description↔code matcher for
  choice (R-0106), property-checked choice (R-0107).
- Running: teacher plans (m2plans.py → corpus_plan1, KHAM-KL P2, research/kham-planning.md), gap1 teacher batch,
  invent8; selftrain on di10 to seed the next gap batch. Re-test plans at ≥ 1.5k plans with PLANFIT logging.

## 2026-12-28 early morning
- Default: store di11 + --fold 8 (loop synthesis). Dev: HE+ 23/85 (27.1%, HE bar met), MBPP+ 67/183 (bar 88).
- First benchmark task solved by synthesis instead of lookup (HumanEval/60). Score otherwise still comes from the
  store (honest note: KHẢM mostly "looks up verified pieces"; self-built solutions are 1 of 23 HE passes).
- Refuted today: learned choice at scale (R-0117), description constants (R-0118), extra loop shapes on MBPP (R-0120).
- Next: description-constrained synthesis; Stitch-style template library; GPU-trained search guide on KHẢM's own traces.

## 2026-12-28 morning
- Default: di11 + --fold 8 --tfill 6. Dev: HE+ 23/85 (27.1%), MBPP+ 68/183 (37.2%; bar 88). Selfval 127/400.
- Self-built answers on dev: HumanEval/60 (loop synthesis), Mbpp/273 (template reused with reordered holes).
- Refuted: description PMI choice (R-0121), two-step template plans (R-0123).
- Open problem stated plainly: with 1–3 examples, wider search adds chance fits faster than right answers; progress
  needs a way to read the description (or to make more checks from it).

## 2026-12-28 afternoon
- Default: di11 + --tfill 6 --fold 8 --fold_split 1 (+ mutation-safe evaluation). Dev: HE+ 26/85 (30.6%),
  MBPP+ 68/183. Selfval 127/400. Self-built dev passes: HE/60, HE/8, HE/62, HE/104 (last three dev-informed), Mbpp/273.
- Task understanding is the bottleneck. Tried and refuted: PMI word↔code relations (R-0121), learned/hand choice
  rules (D-023), own minGRU as a reader (R-0131). A small from-scratch model does not read English task text well
  enough; this is the limit the design names ("ambiguous human language").
- Windows box (MI300X) off-limits until the evening of 2026-12-28 at the owner's request.


## 2026-12-28 evening
Follow PLAN-WEEK.md as an order of work (owner: no deadline, 24/7 at full effort, never stop; after the list, continue from BACKLOG.md). Running: wake.yml FineWeb-Edu 100BT (20 runners), wake_queue.sh (English-PD → Pile → Common Corpus, dedup via assets/seen_fp.npy), local_wake.sh (Gutenberg, Wiki; raw deleted after count), site_crawl.py (7 streams), ia_get.py, R-0136 reader training. Reasoning Gym sets in /mnt/data/kham/rg.

## 2026-12-28 night
- Default M2 unchanged: di11 + --fold 8 --fold_split 1 --tfill 6. Dev HE+ 26/85, MBPP+ 68/183 (bar 88). Selfval 127
  (di13 store 131, not default: dev 25/68).
- Research survey (research/reasoning-survey-2026-12-28.md) tested: LOO gate refuted (R-0145), behaviour-only choice
  refuted (R-0146). Whole-store execution scan: Reasoning Gym 301 → 381/1200 (R-0147); selfval fallback +8 (R-0148,
  leak caught); MBPP dev fallback +1 (R-0149, below bar). KHAM-LL round 1: 7 composed skills (R-0150, refuted).
- Conclusion so far: with 1–3 examples the missing information is in the task text; every cheap symbolic or
  bag-of-words method has been tried. Where checks are plentiful (RG), execution scan over the store works.
- A phi-1-style generator (textbook data + ~300M model) is the literature's answer but needs ~1B teacher tokens;
  the free teacher gives ~10M verified tokens so far → not feasible now (estimate, not measured).
- Next in order: RG zero-score families (readers/adapters + store scan, many checks), teacher gap-filling for MBPP
  coverage (invent8b running), language branch (D-024) per PLAN-WEEK.md.

## PAUSED 2026-12-28 (owner: "TẠM DỪNG KHẢM CHO ĐẾN HẾT TUẦN nhaa vì đang bận")
Paused until the end of the week (through Sunday 2027-01-03). Cron watcher deleted; all local runs stopped (teacher
invent8b at call ≈12325+, m2plans corpus_plan2 from 6000, archive.org and site crawls, wake_queue, RG adapter scan
store_scan2.py unfinished); GitHub wake run 52321526770 (Common Corpus EN 1) cancelled — requeue it on resume.
Resume only when the owner says so. On resume: rerun the RG adapter scan (sbx/store_scan2.py via scan_watch.py with
SCAN_SCRIPT), requeue cc1/cc2 in wake_queue.sh, restart invent8b/m2plans with --start from their logs.

## RESUMED 2026-12-28 (owner: "giờ làm luôn ko chờ nữa")
Pause lifted the same evening. Order of work: D-026 (synthesis of six external research reports,
research/agent-reports-2026-12-28.md). Step 0 first: C0 whole-store coverage census on all 183 MBPP dev + 85 HE dev
(di13, hidden-test oracle, coverage curve by store fraction), then 0a teacher reading-ceiling diagnostic on selfval,
then the methods in D-026 order. Background jobs (invent8b, plan2, archive.org, site crawls, wake queue) restart.
- 2026-12-28 evening: R-0151 C0 done (MBPP: 89 tasks with a right tile in store, union with default 99 ≥ 88; choice
  is the main gap). R-0152 blocked routes rescue 4 MBPP + 3 HE (below the build gate). Next: same-store retrieval
  column R (di13 pipeline with --oracle), 0a teacher reading ceiling on selfval, then M-B difference reader aimed
  at the 31 tasks with a right tile and a wrong answer (privately validated first).
- 2026-12-28 late: R-0153 (same-store R/V: 21 MBPP wrong tasks have the right tile at the chooser; retrieval 7;
  cap 4), R-0154/R-0156 (0a: text decides ~6% self-made / ~10% human-worded ambiguous tasks; code meaning is the
  bigger part), R-0155 cap 48 refuted, R-0157 learned chooser on 0b = hybrid. 0b screening set built (D-027,
  assets/dream/ob0b_dev.jsonl.gz; strong tests in /mnt/data/kham/m2/obp_dev.jsonl; confirm halves local, locked).
  Next: M-A element-level deduction and composition for the 83 MBPP wrong tasks with no right tile anywhere
  (largest group), screened on 0b; then M-B difference reader using the 0b labelled fits (ob_labeled.jsonl).
- 2026-12-28 night: R-0158 M-A v0 (+1 on 0b, off), R-0159 agreement cap refuted on dev (0b disagreed; selfval
  agreed). Screens: selfval predicted dev on the last two choice rules, 0b did not → screen with selfval + dev;
  0b only for 0a-type diagnostics. Next: M-C spec-anchored repair on tasks whose fits are all wrong (55 MBPP),
  repairs limited to constants/comparators named in the text; then RG adapters.
- 2026-12-29 early: R-0160 M-C v0 no effect; R-0161 APPS screen (778 human tasks) valid, di13 176/778; search
  runner now forks per task (hang fix, selfval 131 =); R-0162 APPS human tiles (di14) not adopted (MBPP =, HE =,
  selfval +2, APPS −2). APPS oracle: 273 tasks with fits, 178 with a right fit, 87 ambiguous (first 55).
  Next: measure the per-task gap on MBPP misses again with di14 (store scan S column), then composition of two
  tiles for the S=0 tasks (pre-register on APPS + selfval).
- 2026-12-29 morning: R-0163 split bank refuted; R-0164 gold-field test on RG: G 8 vs R 7 on shared types →
  solving/coverage first (slot names matter more than slot cuts). invent9 running (APPS-seeded topics, Token Lab,
  8 workers); next: at ~10k kept files build di15 = di13 + invent9 and run selfval/APPS/dev (R-0165).
