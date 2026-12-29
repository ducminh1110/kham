# DATA

| Set | Source | License | Size | Use |
|---|---|---|---|---|
| Vietnamese chat (data/train.bin, val.bin) | 5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca, bkai-foundation-models/vi-self-chat-sharegpt-format, MrCookieDev/Vietnamese-Chatting-Dataset (Hugging Face) | see each dataset card; recorded at download time in ~/minichat (prepare.py) | 25.5M train / 0.34M val tokens (8k BPE) | X1, X1b exploratory dev |
| Python code | CPython 3.14 standard library, /usr/lib/python3.14 (tests and idlelib excluded) | PSF License 2.0 | ≈10.6 MB | M0, M1 (code domain, same file split) |
| M1 vi_wiki | wikimedia/wikipedia 20231101.vi, train-00002-of-00004.parquet (Hugging Face) | CC BY-SA 4.0 (Wikipedia text) | ≤ 50M chars train, ≤ 1.5M dev, ≤ 1.5M test | M1 |
| M1 en_wiki | wikimedia/wikipedia 20231101.en, train-00002-of-00041.parquet | CC BY-SA 4.0 | same caps | M1 |
| M1 vi_news | HuggingFaceFW/fineweb-2, data/vie_Latn/test/000_00000.parquet, rows whose URL is one of ~50 Vietnamese news sites (list in prep_m1.py) | ODC-By 1.0 (dataset); page text remains its publishers' copyright, used here only for research measurement as FineWeb-2 permits | all news rows of that file | M1 |
| M1 vi_web | the other rows of the same FineWeb-2 file | ODC-By 1.0 | ≤ 30M chars, train only | M1 |

13-gram overlap train vs eval: to be filled before each training run.
All KHẢM data, stores and logs live on /mnt/data/kham (80 GB SSD), code in ~/minichat/kham.

M1 split: per document by sha1(domain:id) % 20 (0 test, 1 dev, else train); dev/test capped at 1.5M characters per
domain, leftover dev/test documents dropped. 13-gram overlap (16k BPE tokens) recorded in /mnt/data/kham/data/m1/meta.json
and below once prep_m1.py has run.

## M2 intent prior (m2prior.py --wide), 2026-12-26
Code read from locally installed packages, function bodies + docstrings only, for word↔token co-occurrence counts:
Python stdlib train split (PSF-2.0); sympy, mpmath, networkx, pandas, scipy, numpy, numba, joblib, shapely, pygments
(BSD); nltk, jax (Apache-2.0); setuptools, pip, rich, trimesh, pydantic, markdown_it (MIT). Licences taken from each
package's metadata. 43,999 documented functions; 84 dropped for a 13-token overlap with any HumanEval+/MBPP+
reference solution.

## M2 mined sketch library (m2mine.py → assets/sketches.json.gz), 2026-12-26
Same licensed corpus as the intent prior (stdlib train split + BSD/MIT/Apache packages). 187,901 functions read; 153
dropped for a 13-token overlap with HumanEval+/MBPP+ reference solutions; 7,800 return expressions abstracted;
860 templates with ≥ 2 occurrences kept.
Comprehension library (m2mine.py --sub → assets/sketches_sub.json.gz): same corpus and decontamination; comprehensions,
generator calls and returns anywhere in a function, free local names as holes; 87,743 expressions, 11,858 templates
(≥ 2 occurrences); the search keeps the 3,000 most frequent that do not call a hole.

## M2 learned generator corpus (m2lm.py data, built on the GitHub runner), 2026-12-26
Functions (source segments) from the Python 3.13 stdlib (PSF-2.0) and these packages, licences from their metadata:
sympy, pandas, scipy, networkx, numpy, mpmath, pygments, joblib, toolz, idna, click, jinja2, werkzeug, flask,
python-dateutil (BSD); nltk, requests, sortedcontainers (Apache-2.0); setuptools, pip, rich, pydantic, markdown-it-py,
more-itertools, attrs, urllib3, pytz, six (MIT); packaging (Apache-2.0 or BSD). Exact duplicates removed; any function
with a 13-token overlap with a HumanEval+/MBPP+ reference solution dropped (local test build: 112 of 142k).

## TheAlgorithms/Python (MIT), 2026-12-26
git clone --depth 1 https://github.com/TheAlgorithms/Python (commit 9059f70e, 1,608 .py files, 28 MB) into
/mnt/data/kham/corpus/thealgorithms. Used only by parsing (ast) to build function tiles (m2retr.py,
KHAM_EXTRA_CORPUS); tiles run only in the sandbox. 13-token overlap with any HumanEval+/MBPP+ reference solution
→ tile dropped (59 dropped over all sources). Tiles now: 4,888 (497 KB), incl. 930 carrying stdlib imports or
same-file helpers.

## More task-like corpora for tiles, 2026-12-26 (git clone --depth 1 into /mnt/data/kham/corpus)
keon/algorithms (MIT), OmkarPathak/pygorithm (MIT), norvig/pytudes (MIT; notebook code cells),
trekhleb/learn-python (MIT), 30-seconds/30-seconds-of-python (CC BY 4.0; ```py blocks of the snippet .md files;
attribution: 30-seconds-of-python contributors, https://github.com/30-seconds/30-seconds-of-python).
Parsed only (ast); same 13-token decontamination (94 tiles dropped over all sources).
Added: exercism/python (MIT; exercise example solutions), donnemartin/interactive-coding-challenges (Apache-2.0;
.py and notebook code). Tiles: 7,369 (710 KB), 109 dropped for benchmark overlap.

## Language understanding (L0, R-0041)
- Programming English: docstrings and comments extracted (parse only) from the licensed code corpora already listed
  here; /mnt/data/kham/m2/code_english.txt (36 MB).
- Wikipedia en/vi: same parquet files as M1 (CC BY-SA 4.0).
- Evaluation only: SimLex-999 (Hill, Reichart, Korhonen 2014; research resource, cited, not trained on),
  /mnt/data/kham/eval_lang.
Added (D-012): walkccc/LeetCode (MIT), qiyuangong/leetcode (MIT), geekcomputers/Python (MIT),
kennyledet/Algorithm-Implementations (MIT). zhiwehu/Python-programming-exercises was cloned and deleted: no licence.
Methods of solution classes that never use self are lifted into plain functions; LeetCode-style files may use
math/collections/heapq/bisect/itertools/functools/string/re/operator without importing them (import added).
Tiles: 12,085 (1.14 MB); 325 dropped for 13-gram overlap with HumanEval+/MBPP+ solutions.
Added: more_itertools (MIT), toolz (BSD-3), boltons (BSD), funcy (BSD), pydash (MIT), inflection (MIT),
humanize (MIT), python-dateutil (BSD-3), from PyPI. 12,327 tiles.
Declined (owner asked 2026-12-26 for unlicensed books/tutorials "for testing only"): not used, because the protocol
requires licensed data and the tile store is published in this public repo verbatim. Licensed tutorials are used instead.
Added: anthropics/skills (every skill folder carries Apache-2.0 LICENSE.txt, checked one by one): 75 .py files for
tiles, SKILL.md prose for programming English (L0). Declined: x1xhlol/system-prompts-and-models-of-ai-tools (owner
asked 2026-12-26): leaked prompts of commercial products, not a licensed skills set; hard rule on commercial-model
material.
Skills and prompt-tooling repos (owner's list, 2026-12-26), /mnt/data/kham/corpus_skills, manifest.jsonl there:
MIT: obra/superpowers, VoltAgent/claude-code-skills, github/awesome-copilot, danielmiessler/Fabric, mattpocock/skills,
wshobson/agents, microsoft/skills, sickn33/agentic-awesome-skills, vercel-labs/skills, agentsmd/agents.md,
promptfoo/promptfoo, stanfordnlp/dspy, Meirtz/Awesome-Context-Engineering; Apache-2.0: huggingface/skills,
google/skills; CC-BY-SA-4.0: trailofbits/skills; CC0: jqueryscript/awesome-claude-code; GPL-3.0: ai-boost/awesome-prompts
(language data only, attribution kept). f/prompts.chat (no licence declared): the owner states (2026-12-26) that
they obtained permission from the authors of repos without a licence file; used on that basis.
Not used: x1xhlol/system-prompts-and-models-of-ai-tools, dontriskit/awesome-ai-system-prompts,
langgptai/awesome-system-prompts: leaked prompts of commercial products; the rights belong to those companies, not to
the uploaders, so the uploaders' permission does not cover them (hard rule on commercial-model material).
Kept: .py/.md/.ipynb/.txt (and .csv for prompts.chat); code → tiles, prose → programming English (L0).
Rosetta Code (christopher/rosetta-code on Hugging Face, GFDL 1.2, Rosetta Code contributors): 1,139 Python
solutions in /mnt/data/kham/corpus/rosetta_python (task name kept as attribution in each file). R-0060: 15 usable
tiles; not in the published store.

## Distillation teacher (D-017), 2026-12-27
- deepseek/deepseek-v4.1-flash-1214 (open weights, MIT licence per its release; MIT places no restriction on using
  outputs to train other models), reached through an OpenAI-compatible router chosen by the owner. Only task
  descriptions from licensed docstrings are sent (m2distill_tasks.py: 32,556 tasks; any description with a 13-gram
  or word-Jaccard ≥ 0.5 match to a HumanEval+/MBPP+ prompt sentence is dropped). Outputs are kept only if their own
  asserts pass in the sandbox; kept files are re-filtered by m2decon/13-gram when tiles are built.

## 2026-12-27 · AMD Token Lab teacher
DeepSeek-V4.1-Flash served by AMD Token Lab (owner's account). Weights MIT; same teacher as D-017. Output kept only if
it passes its own asserts in the sandbox and the benchmark decontamination. Corpus: /mnt/data/kham/corpus_invent5.
Gemma and Meta models on the same service are not used (their terms restrict training other models on outputs).

## codeparrot/github-code-clean (D-019, 2026-12-27)
Hugging Face dataset, card licence Apache-2.0. Used: Python files whose per-file licence field is MIT, Apache-2.0,
BSD-2/3, ISC, Unlicense or CC0. Benchmark-overlap files dropped (13-token windows vs HumanEval+/MBPP+). Token ids only,
kept on /mnt/data/kham/pretrain/ids; not redistributed.

## English reading corpus (D-024, 2026-12-28) — /mnt/data/kham/en
| Source | What | Licence | Size |
|---|---|---|---|
| wikimedia/wikipedia 20231101.en (Hugging Face mirror) | 6.4M English articles | CC BY-SA 4.0 / GFDL | 11.6 GB parquet |
| manu/project_gutenberg, en split (Hugging Face mirror) | English Project Gutenberg books | public domain (US); Gutenberg licence header | 12.2 GB parquet |
| Standard Ebooks | not downloaded: robots.txt disallows automated downloads of /ebooks/*/downloads/* (claude-user listed); bulk access is for patrons. Their books are re-edited public-domain texts largely covered by Gutenberg. |
| archive.org texts | not bulk-downloaded: the texts collection mixes public-domain scans with in-copyright lending books; the public-domain part largely overlaps Gutenberg. |
Gutenberg's own site asks robots to use mirrors, so the Hugging Face mirror is used instead of crawling gutenberg.org.
Internal research use only; not redistributed.

### Owner-suggested large sources (2026-12-28) and how each is used
The data disk has ~36 GB free after Wikipedia en (11 GB) + Gutenberg en (12 GB). Sources larger than that are
read in a stream on GitHub runners (20 × ARM, 14 GB disk each) and only KHẢM's compact statistics are kept
(the wake phase: read once, keep counts) — raw text is not stored.
| Source | Licence / access | Plan |
|---|---|---|
| HuggingFaceFW/fineweb(-edu) | ODC-By | stream shards on runners; fineweb-edu first (educational filter) |
| allenai/dolma | ODC-By (mixed sources) | stream later if useful |
| monology/pile-uncopyrighted | "other": Pile minus copyrighted subsets | stream; includes PubMed Central, arXiv, StackExchange, FreeLaw |
| EleutherAI/the Pile (full) | contains Books3 (pirated books) | not used; the uncopyrighted version covers the rest |
| PleIAs/English-PD | public domain books (~78.6B words per the card) | stream on runners |
| Stack Exchange dump (archive.org) | CC BY-SA | wanted: programming questions ↔ code is directly a task-reading corpus |
| arXiv, PubMed Central OA, PLOS, DOAJ, NCBI Bookshelf OA, OAPEN/DOAB, Open Textbook Library, NAP | open access, mostly CC BY | via pile-uncopyrighted where present; direct later |
| OpenAlex, CORE, BASE | metadata / aggregator indexes | used only to find open-access full texts |
| HathiTrust, Harvard Library PD corpus (Institutional Books) | bulk access needs an agreement / gated terms | not downloaded: the owner must accept the terms; tell Claude when done |
| archive.org texts | mixed copyright | only items marked public domain, if any are needed beyond Gutenberg / English-PD |
| Standard Ebooks | robots.txt forbids automated downloads | not downloaded |
archive.org (owner request 2026-12-28, "crawl sách công cộng"): /mnt/data/kham/en/ia_get.py — English texts dated
1850–1929 (US public domain) from library-scan collections (americana, toronto, cdl, library_of_congress,
bostonpubliclibrary), excluding access-restricted items; OCR text only, gzipped; 1 request/s, generic UA, 10 GB cap.
Disk rule (owner, 2026-12-28): "train xong đến đâu xóa đến đó" — raw text is deleted as soon as KHẢM has read it
and its compact statistics are saved and checked.

### Owner's source list, 2026-12-28 (40 English, 17 Vietnamese, 5 English–Vietnamese)
Rule for all: licensed or public-domain text; huge web corpora are streamed on runners and only counts are kept;
sources needing an agreement or with unclear rights are left until the owner settles them.
English, stream on runners (counts only): FineWeb, FineWeb2, Dolma, Falcon RefinedWeb (ODC-By), C4 (ODC-By),
Common Crawl (only via the filtered corpora above, not raw WARC), Common Corpus / PleIAs Common Corpus (open
licences), PleIAs English-PD, Pile Uncopyrighted. The full Pile is not used (Books3).
English, downloaded: Wikipedia en (done), Gutenberg en (done), archive.org public domain 1850–1929 (running).
English open access, later, by API/bulk where allowed: OAPEN, DOAB, Open Textbook Library, OpenStax (CC BY),
MIT OCW (CC BY-NC-SA, internal research only), S2ORC (ODC-By, needs a Semantic Scholar API key: owner),
arXiv (bulk via Kaggle/S3), PubMed Central OA subset, PLOS, DOAJ, NAP, NCBI Bookshelf OA, NIST, NASA NTRS, ERIC,
WHO IRIS, UNESDOC, World Bank OKR (mostly CC BY / public domain), Stack Exchange dump (CC BY-SA; first priority
for task reading). OpenAlex, CORE, BASE: indexes used to locate open full texts.
Not yet: HathiTrust (agreement), Harvard Institutional Books (gated; this machine has no Hugging Face login —
the owner must run `hf auth login` here), Standard Ebooks (robots.txt forbids automated downloads).
Vietnamese: CulturaX vi, OSCAR-2301 vi (gated on Hugging Face: owner login needed), Vietnamese Corpus Large,
Vietnamese Combined Corpus, VietVault, BKAI news, ViSoBERT data, Vietnamese pretraining datasets, TienNV corpus,
VLSP resources (registration), government legal texts (public). Not taken: VJOL, National Library Hán Nôm and
doctoral theses, NASATI, VNU and UEH repositories (rights per item unclear; theses are in copyright).
English–Vietnamese: PhoMT (first; fits the design's bilingual analogy), OPUS, Tatoeba (CC BY), WIT³ (TED,
CC BY-NC-ND, research only), FLORES-200 (evaluation only, never trained on).

### Owner's Vietnamese book/library list, 2026-12-28
Take (open licence or public text): VOER (voer.edu.vn, CC BY), VOCW (CC BY), Let's Read Asia (CC BY),
sachthieunhimienphi.com only where a book is marked free/CC, legal texts vanban.chinhphu.vn and vbpl.vn (public
documents), avnuc open-education materials where licensed.
Not crawled: book-sharing sites carrying in-copyright books without the publishers' licence (sachweb, sachvui,
sachhoc, thuvienpdf, thuvienmienphi, tailieuxanh, thuviensach, ebook.edu.vn, edu.net.vn), publishers' shops
(stbook, nxbctqg, nxbtre, nxbhcm, nxbkimdong, nxbphunu, nxbxaydung), and library systems that need a login or an
agreement or hold in-copyright theses (thuvientphcm, catalog.tlu, thuvienso.hau, NLV luanan/baochi/sach, HNUE
lib/opac, stinet, emiclib, luanvan.moet, repositories.vnu).
Also (owner, 2026-12-28): VOER and giaoducmo.avnuc.vn (per-item licence); Vietnamese works on Wikimedia Commons,
Gutenberg and archive.org marked public domain or open; STBook only items marked open for reuse. Not crawled:
ViLIB, SachWeb, Open Library lending, university/city digital libraries behind logins.

### Dictionaries and English-learning sites (owner, 2026-12-28)
Dictionaries: Open English WordNet 2026 JSON (CC BY 4.0) downloaded to /mnt/data/kham/en/dict; Kaikki/wiktextract
English Wiktionary extract (CC BY-SA, next); Open Multilingual WordNet (per-wordnet licences, for en↔vi);
open-dictionary (check licence before use).
Learning sites — take: Simple English Wikipedia (CC BY-SA; via the Wikimedia dump), VOA Learning English (US
government work, public domain), americanenglish.state.gov (public domain where marked), The Conversation
(CC BY-ND, unmodified text only). Not bulk-crawled (all rights reserved or automated downloads forbidden):
British Council LearnEnglish / TeachingEnglish, BBC Learning English, Cambridge, Oxford Learner's, USA Learns,
ELLLO, ESL-Lab, Breaking News English, News in Levels, Perfect English Grammar, Grammar Monster, EnglishClub,
UsingEnglish, ThoughtCo, Purdue OWL, Test-English, Agendaweb, ManyThings, Dave's ESL Cafe, ReadWorks, CommonLit,
Newsela, ReadTheory, Literacy Minnesota, ESL Fast, ISLCollective, BusyTeacher, OneStopEnglish.
Owner's 4-way split (explanations / examples / exercises with answers / transcripts) is kept as metadata;
exercises with answers are held out for evaluating reading, never trained on.
Owner statement 2026-12-28: British Council, BBC Learning English, Newsela, CommonLit and ReadWorks agreed by
email to be crawled; Oxford and Cambridge refused (excluded). The 13 Vietnamese English-learning sites (venglish,
englio, engligo, tienganhdelam, englishbase, spage, bea, vnenglishtv, wele-learn, voca, grammar.vn, ptc,
voatiengviet học tiếng Anh) also gave permission per the owner. Internal research use only, not redistributed.
Crawler: site_crawl.py — same host only, robots.txt respected, ≥1.5 s between requests per site, page cap per
site, text only. Exercises with answers are kept apart for evaluation.
Owner statement 2026-12-28 (second list): permission obtained by email for vstepowl, nativas, inglit, eazitest,
tracnghiemaz, ielts-solutions, vstep.edu.vn, vietstudying, therealielts (grammar/vocab/mocktest), dolenglish,
izone, langmaster, tuvung.edu.vn, loigiaihay, vietjack, tuyensinh247, hocmai, vndoc; dictionaries (Longman,
Merriam-Webster, Collins, WordReference, Reverso, Linguee, Ozdic, Just-the-Word, Ludwig, SKELL, Fraze.it,
Etymonline, VDict, Glosbe, HelloChao, TFlat, Coviet, VNEDICT, VIKI, Vtudien, Wordnik, YourDictionary, OneLook,
TheFreeDictionary); learning sites (ARLTS, HọcTA, LanguageGuide, ESL Gold, EnglishPage, EnglishTestStore, Exam
English, ESL Lounge, English Maven, VOCA subsites); writing centres (Manchester Phrasebank, UNC, Harvard, GMU,
Toronto, Purdue OWL ESL), OpenLearn, MIT OCW linguistics. Same crawler rules; per-site page cap 3,000–4,000.
Open dictionaries (WordNet, Wiktionary extract) are used first; dictionary sites add examples and collocations.
stash.sh: spill files to private ducminh1110/kham-data release assets when /mnt/data runs low; local copy deleted only after HTTP 201.

## 2026-12-28 · Stack Overflow + Python docs (owner request)
- HuggingFaceH4/stack-exchange-preferences, data/Stackoverflow.com (335 parquet, CC BY-SA 4.0): Python questions only;
  top-level functions from answers with score >= 1 → /mnt/data/kham/corpus_so, each with attribution URL and author.
  Raw parquet deleted after extraction (so_all.sh). No code is executed during extraction (ast parse only).
- Python 3.15 docs text archive (PSF licence): function examples (itertools recipes etc.) → /mnt/data/kham/corpus_pydocs.
- Self-learned skills (KHAM-LL): programs verified on hidden checks of training tasks → /mnt/data/kham/corpus_ll*.
- 0b screening (D-027): MBPP full release (google-research/mbpp, CC BY 4.0, Austin et al. 2021), tasks outside
  MbppPlus only; exercism/problem-specifications (MIT). Validation only.
- APPS (codeparrot/apps, MIT; Hendrycks et al. 2021): call-based introductory/interview problems (Codewars style),
  LeetCode class problems skipped. Screening set and source of human-worded choice labels (apps_build.py); dev half
  in assets/dream/apps_dev.jsonl.gz, confirm half local and locked.
- APPS human solutions (MIT) as tiles: call-based problems not in apps_dev/apps_confirm (919 problems, 2,740
  solution files, ≤3 per problem), problem text as module docstring (apps_corpus.py). 2,138 new tiles after the
  13-gram benchmark check (71 dropped) and dedup → store di14 (90,678 tiles).
- invent9 (2026-12-29): teacher exercises (DeepSeek-V4.1-Flash, MIT, Token Lab) with APPS problem openings (MIT) as
  topics (topics_apps.txt, 8,213; apps_dev/confirm problems excluded); sandbox-verified, benchmark-likeness filter.
- corpus_invent9b (2026-12-29): same as invent9 (APPS problem openings as topics, start offset 2000), teacher
  DeepSeek-V4.1-Flash (MIT) through the tokenrouter free endpoint, started because the AMD endpoint returned 429.
