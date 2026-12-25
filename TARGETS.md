# TARGETS

## Resources (protocol section 4; the owner left the {{...}} fields empty, so the agent filled them with what exists, owner may change)
- HARDWARE: 1 VM, 8 cores ARM Neoverse-N1 (no AVX-512), 15 GB RAM (≈5 GB free beside other work), 100 GB system
  disk + 80 GB data SSD (/mnt/data), no GPU. Free Google Colab T4 sessions when available (not guaranteed).
- WEAK_MACHINE: the same VM (8 cores, no GPU, ≤ 8 GB used).
- MAX_TRAIN_HOURS: 24 (suggested default). MAX_EXPERIMENT_HOURS: 2 (suggested default).
- DAYS_PER_MILESTONE: 7 (suggested default). CLOUD_BUDGET: 0 (free tier only).

## M0 (looked up 2026-12-25)
No external numbers needed: the baseline is KN 5-gram measured by us on the same tokens and harness.
- Vietnamese chat, 2.44M tokens, dev-B: KN5 3.212 nats/token (assistant tokens).
- Python stdlib, dev: to be measured.
