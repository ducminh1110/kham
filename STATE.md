# STATE (2026-12-26)
- Milestone: **M0 passed** (R-0014, test gain 0.0765 nats). Now: **M1** (vi + en + code language modelling, bits/byte).
- Best M0 system: strong exact side + HDC key v2 (k = 32, τ = 128).
- Running: run_chain3.sh → prep_m1.py (dedup + split + BPE 16k + 13-gram decontamination) on /mnt/data/kham/data/m1.
- Next: m1eval.py on dev (KN4/5/6, KN+∞, KHAM v0.3), transformer baselines at equal time and 60 min, C0 size table.
- Owner directions logged: proprietary runtime, dedup tooling (done), compact files (research/compact-files.md).
- GPU: Colab T4 503; Modal needs a payment method. CPU only for now.
