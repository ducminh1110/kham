# DECISIONS

## D-001 · 2026-12-25 · v0.1 → v0.2 (owner)
X1 failed (KHẢM A+ 4.26 nats vs 4-gram 3.44, same data). The owner moved the token level to exact counting and
kept HDC only as a fallback (DESIGN.md v0.2). Level R0.

## D-002 · 2026-12-25 · M0 data (agent)
The protocol defines M0 on held-out Python code. Licensed Python source available offline on this machine:
the CPython 3.14 standard library (PSF License 2.0, ≈10.6 MB, 556 files outside tests/idlelib).
Chosen because the license is clear and no download or crawling is needed. Split by file (hash of path) into
train/dev/test. Risk: a single code base, one style; recorded as a limitation.
Owner's earlier choice "Vietnamese only" applied to the MiniChat transformer run; the new protocol explicitly
asks for code in M0/M1, so code is used for KHẢM from here on.
