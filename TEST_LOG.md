# TEST_LOG (every touch of a test set)

| Date | Milestone | Test set | Run | Why |
|---|---|---|---|---|
| (none yet) | | | | |

Note: in E0/X1 (before this protocol) the "score" slice was val.bin tokens 0–100k of the Vietnamese chat set.
From now on that slice is treated as dev-B (a development set), not a test set.

## 2026-12-26 · M0 test run 1 of 2
Script x1t.py (pre-registered in JOURNAL 2026-12-26), seed 4, tag x1t_py_s4. Started after 3 dev seeds
(mean gain 0.1236 over base+S; 0.090 over the strong exact side). Result: see RESULTS R-0014.
Result run 1: gain 0.0765 nats on test (pass). No second test run needed for M0.

## 2026-12-26 · M1 test run 1 of 2
m1eval.py --split test --orders 4,5 (tag m1_test); m1_tfeval.py tf5/tf60 --split test. Result: RESULTS R-0017.
Result run 1: pass in all four domains (R-0017). No second test run needed for M1.
