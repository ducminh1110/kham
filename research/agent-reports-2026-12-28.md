# Six external research reports on reading the task text (2026-12-28): evaluation and synthesis

The owner had six outside agents answer the same brief (agents 1, 2, 3, 4, 6; agent 5 not received). Claims were
checked against this repo's logs before use.

## Grades
| Agent | Grade | Grounding | Main problems |
|---|---|---|---|
| 3 | 9/10 | Read RESULTS/JOURNAL/DECISIONS; every cited fact checked true (R-0113 oracle 80, R-0129 dev-informed gains, R-0136 control 0.862 vs 0.916, D-020 166M minGRU 19–30% parse, R-0062 same ceiling without word filter) | Minor: some ranges optimistic for RG |
| 6 | 8/10 | Read RESULTS (R-0145..0150 correct, R-0149 41/19/96/68→69 correct) | Dense; a few gates without baselines |
| 2 | 8/10 | Only the file list; marks [E]/[M] honestly; good statistics warning | Store size wrong (130–160k; true 88,540); R-0149 already ran a partial census |
| 4 | 6/10 | No browsing or repo access (said so); figures from memory | Store size wrong; report truncated; long generic DSL design; RG ranges unsupported |
| 1 | 4/10 | Generic | Method 1 calls the teacher at inference (breaks the no-outside-weights rule) and seeds tests from benchmark prompts (leakage), marked ✅; invented baselines ("recall@100 ≈ 40%"); arithmetic errors (200k functions ≠ 500M tokens; 150M×2B ≈ 3–4 GPU-hours, not 40) |

## Consensus (agents 2, 3, 4, 6 agree; matches our own logs)
1. A perfect chooser over current fits gives 80–81 < 88 (R-0113). Coverage must grow; choice alone cannot pass M2.
2. Measure first: whole-store census with hidden-test oracle, and a check of whether the text even decides the
   ambiguous cases (agent 2: 40-case audit; agent 3 step 0a: teacher reading ceiling as a diagnostic only).
3. Element-level deduction (map/filter/sort/fold witnesses): turns 1–3 examples into many sub-examples. Proposed in
   our survey, never run.
4. Ask narrow questions instead of scoring whole programs: compute a difference signature between disagreeing fits
   (boundary, any/all, first/last, duplicates, empty case, order) and read only that; abstain when unsure.
   Train on counterbalanced pairs (teacher describes both original and mutant) so text-blind models score 50%.
5. Spec-anchored repair: edit a near tile only at the node the parsed phrase licenses (agents 4, 6).
6. Do not scale the free-text generator now (D-020 evidence); a 2–10M bidirectional GRU reader/judge is the right size.
7. Judge by paired gains/losses; ±2 on 183 is noise (sign test needs ≈ 6–0). Build a human-worded validation set
   (agent 3: 300–500 licensed docstring+doctest tasks, sources held out of the store) as the gate between selfval
   and dev.
8. Rejected by most: Engram/RETRO/kNN-LM/PKM now, full CCG for all English, controlled-language rewriting, more
   voting/behaviour rankers, wider search.

## Honesty corrections we accept
- HE+ 26/85 includes three dev-informed gains (R-0129): 23/85 (27.1%) without them, still above the bar.
- The dev halves have been used by >100 runs; only the test half is clean.

## Agent 6 addendum (three more checks), assessed
- #8 Observational-equivalence merging may delete the right subprogram before any reader sees it. Checked:
  m2search.py expression search merges expressions with equal outputs on the visible examples (lines 6, 414). So the
  check applies. Pilot: keep at most one extra behaviourally different representative per merged value, split by
  two cheap in-domain probes (no labels, ≤ 5% budget); arms: base / random extra / probe extra; success oracle
  ≥ +5/200 vs base, ≥ +2 vs random, final ≥ +2. Cheap; added to D-026 right after C0.
- #9 Contrast pairs with the same examples and different meaning (first even vs smallest even) plus paraphrase pairs
  that must not change the reading. Good periodic test for any reader; becomes part of 0b.
- #10 Value of each meaning field before writing a parser: give the solver gold fields (main op, argument roles,
  boundary, order, quantifier) one at a time and all together, on private tasks. Gold fields must come from the
  task generator's own spec (self-made DSL tasks), not from hand-labelling dev tasks. Decides whether the reader is
  worth building and which field first.
Grade for agent 6 unchanged at 8/10, upgraded to tie with agent 3 on practicality: #8 found a real, checkable
risk in our own code.

## Agent 6 "KHẢM Core v2" (separate matching from solved), code claims checked
m2search.py is unchanged since commit e819bfce, so the cited lines are current. All three claims are TRUE:
1. search.add (456–473): an expression whose outputs equal the target goes to `matches` and returns before it can
   enter `bank`, so a match is never a sub-expression of a larger candidate (a-b found ⇒ abs(a-b) only reachable by
   other paths). `raise Done()` at k matches ends the search.
2. search (425–473): non-matching expressions are merged by the repr tuple of their outputs on the visible examples
   (observational equivalence); one representative is kept (same as addendum #8).
3. solve (1372–1427) and tiles_in_child (1164–1192): when any tile fits (`--retr < 0`), StopIteration skips
   expression search, and plans, repair, tfill, fold, funcs_fb, scan and gen are all gated on `not fits` /
   `not sol and not tile`. Combined with R-0113 (55 MBPP dev tasks have only wrong fits), a wrong-but-fitting tile
   currently blocks every other route on those tasks. This is the most important finding of the six reports.
Plan (D-026 amended): observation mode first (count per task hit_not_expanded, collision_by_role,
route_skipped_after_fit on self-made tasks), then flags A retain_hits, B split_bank, C challenge_fit, each
switchable, against a same-cost random-expansion control. Gates as proposed (≥ 6/200 more tasks with a right
candidate than base, ≥ 3 more than random; ≥ 4 net right, ≤ 2 lost; p95 time ≤ 1.2×).
Grade for agent 6 raised to 9/10 (ties agent 3): it read our code and found real, checkable design faults.

## Agent 6 document 4 ("learn fast, reason deep"), checked
All cited figures match RESULTS.md: R-0113 (135/80/55/48), R-0131 (63 vs 36/45 on the 135), R-0125 (fallback fired
on 1 task), R-0126 (selfval 109→116, MBPP+ 68→66), R-0144 (+29,057 tiles, base 88→92, plus 68), R-0127, R-0136.
Correction accepted: "choice loses ≈ 13" compared 80 (tile oracle) with 67 chosen *including* expression-search
solves; on the same 135 tasks the gap is 80 − 63 = 17 (R-0131), and the two sets differ.
Taken into D-026:
- B0/B1/B2/B3 as the concrete test of route skipping: B0 log everything (first_fit_route, skipped_routes, pool,
  budget left); B1 +10% budget to the current path (cost control); B2 same +10% spent on one blocked route, answer
  kept (measures new right candidates); B3 budget moved, not added, with the conservative replacement rule.
  Gates: B2 ≥ +6/200 tasks with a right candidate vs B0 and ≥ +3 vs B1; B3 ≥ +3 net.
- Real-error contrast data: wrong candidates that the frozen pipeline actually produces on private one-example
  tasks, minimal distinguishing input from a private reference, counterbalanced re-worded task that flips the
  answer, plus "undecidable" labels; controls: no text, swapped text, no function name.
- Decision-point learning (flip one decision, rerun with same budget, keep the state→decision pair that turns
  wrong into right): a training-signal generator for the route policy; after Core v2 flags.
Not taken now: six-week frontier-comparison programme (right method, wrong time).
Grade unchanged: agent 6 is the strongest overall (four documents, every checked claim true, read our code).

## Agent 6 document 5 (decision handbook, read our commit 9457925e), checked
Cites our own D-026/JOURNAL/synthesis at 9457925e correctly. Literature figures consistent with what we know: COGS
96–99% in-distribution vs 16–35% generalization split; CRNN 8.3M params trained on ~8M synthetic images;
MobileNet 0.5-224 ≈ 1.3M params / 149M mult-adds, 0.25-224 ≈ 0.5M / 41M (Table 6); CLEVR program executor near
full supervision with 18k programs. Taken:
- C0 report columns per task: B default right, R right tile in di13 retrieval list, V right tile reached the chooser,
  S right tile anywhere (whole-store scan), G right program from composition routes, U unknown (timeouts, skipped
  tiles, missing shards); one primary cause per wrong task; intersection with the 68 already right (the number
  that decides whether 88 is reachable); nested 25/50/100% samples plus a curve that drops whole source families.
- M-A without fake labels: keep/drop decided only when every feasible alignment agrees (prefix/suffix feasibility
  tables, O(n·m)); value-only filters must treat duplicates alike; otherwise "unknown". Arms A0/A1 greedy/A2.
- Diagnostic "give the system the right part" tests (gold fields, a right program planted in the pool, the AST site
  without the edit, the edit without the site) on private tasks only.
- Vision (owner's live-vision request) starts with printed tables and simple bar charts: four-way A/B/C/D
  diagnosis (gold data+gold program / gold data+KHẢM reading / KHẢM vision+gold program / both), anti-shortcut
  controls; text layer of PDFs before OCR; own CNN+BiGRU+CTC only when needed. After M2 is locked.

## Agent 6 audit of docs/STATUS-2026-12-29.md (2026-12-29), checked against the repo

Checked and correct:
- STATUS mixed the R-0151 split (di11 chooser window × di13 store) with same-store numbers. R-0153 is the right
  breakdown: of 115 wrong MBPP tasks, 21 have a right tile at the chooser, 4 lose it to the cap, 7 to retrieval,
  83 have none in any measured column. STATUS §4 and §6 corrected ("a third" → about three quarters).
- R-0113's 80–81 was a di11 40-fit window, not the store. Corrected.
- R-0156: the teacher saw ≤ 8 candidates with a right one guaranteed (subset random 51.8), so "74 vs KHẢM 44" is not
  a reading gap; the fair comparison is the paired 74 vs 65 (11 wins, 2 losses). Corrected.
- R-0155: --oracle runs score lower than default (HE 21 vs 25), so they are not paired baselines. Already noted there.
- Choice alone reaches 88 only by rescuing 20 of 21 with no new loss. Agreed.
Adopted from the report: experiment A (switch the answer only when a text-anchored relation decides a real
disagreement, with a shuffled-description control) as R-0166; experiment B (frames with one typed operator hole learned
from code variants) as R-0167, after A. Its four "real reasoning" checks are kept for after M2 work (BACKLOG).
Not checked by agent 6 and still open: invent9 results; cleanliness of the whole store beyond the 13-gram filter
(paraphrased benchmark copies). Added to the R-0165 decontamination step: normalised-text and name-free AST checks.
