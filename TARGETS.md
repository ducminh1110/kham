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

## M1 (2026-12-26)
Pass rule (protocol): bits-per-byte on held-out Wikipedia vi, Wikipedia en, Vietnamese news and Python code below the
best n-gram / ∞-gram; the gap to a small transformer trained for the same time is measured and reported.
No external numbers are used: every baseline is trained and measured by us on the same tokens and harness
(m1eval.py, m1_tfeval.py):
- n-gram: interpolated modified Kneser-Ney, orders 4/5/6, best order per domain.
- ∞-gram: longest-suffix count estimate over a suffix array of the train stream (Liu et al. 2024, "Infini-gram"),
  interpolated with KN (EM weights per bin, 2-fold over documents).
- transformer: the MiniChat CPU trainer (RoPE, QK-norm, ReLU², Muon), same train tokens, same 8-core CPU, wall time
  equal to the KHẢM train time and 60 minutes.
Known weakness of the rule, stated in advance: KHẢM v0.3 contains the n-gram and ∞-gram as components, so beating them
mostly measures what the online caches add. The informative number for M1 is the gap to the transformer.

## M2 targets (read 2026-12-26)
Sources: https://evalplus.github.io/leaderboard.html and its data file https://evalplus.github.io/results.json
(HumanEval+ v0.1.10, MBPP+ v0.2.0 with 399 tasks per the page notes; greedy pass@1; no date field in the JSON).
Open models ≈ 1B (HumanEval / HumanEval+ / MBPP / MBPP+):
- DeepSeek-Coder-1.3B-base: 28.7 / 25.6 / 56.9 / 47.9  ← **primary M2 target (base, completion)**
- DeepSeek-Coder-1.3B-instruct: 65.9 / 60.4 / 65.3 / 54.8 (stretch)
- codegemma-2b: 26.8 / 20.7 / 55.6 / 46.6 · CodeGen-2B: 24.4 / 22.6 / 46.3 / 36.0 · StarCoderBase-1B: 14.6 / 12.2 / – / –
These are self-reported by the leaderboard (cited, not measured by us). Per protocol 5.3 we run the target on our
own harness when the machine allows (1.3B on CPU: to be measured once the harness exists).

## Milestone ladder (owner's protocol, section 5, verbatim rows)
| Mốc | Nội dung | Đo bằng | Điều kiện qua |
| --- | --- | --- | --- |
| M0 | HDC có giá trị không | X1b: bits/token trên code Python giữ lại | KN5 + HDC < KN5 ít nhất 0,05 nats, 3 seed |
| M1 | Mô hình ngôn ngữ cơ bản Việt + Anh + code | bits-per-byte trên tập giữ lại: Wikipedia vi, Wikipedia en, tin tức vi, code Python | Thấp hơn n-gram/∞-gram tốt nhất; khoảng cách với transformer nhỏ cùng thời gian train được đo và báo cáo |
| M2 | Viết hàm đúng | HumanEval+ và MBPP+ (EvalPlus), pass@1 | ≥ model open cỡ ~1B (tra số trong `TARGETS.md`) |
| M3 | Giải toán | GSM8K, MATH-500. Khuyến khích giải bằng cách sinh chương trình rồi chạy | ≥ model open cỡ ~1B |
| M4 | Hiểu Việt và Anh | VMLU (tiếng Việt), MMLU-Pro (tiếng Anh), bộ làm theo chỉ dẫn song ngữ tự xây, có người chấm mẫu | ≥ model open cỡ ~1B ở cả hai ngôn ngữ |
| M5 | Lập trình thi đấu, không nhiễm dữ liệu | LiveCodeBench, chỉ bài ra sau ngày chốt dữ liệu train | ≥ model open cỡ ~7–8B |
| M6 | Lập trình tác tử | SWE-bench Verified (tập con), Terminal-Bench | ≥ model open cỡ ~7–8B |
| M7 | **Mục tiêu cuối** | Cùng harness: LiveCodeBench v6, SWE-bench Pro, Terminal-Bench 2.1, GSM8K/MATH-500/AIME, VMLU, MMLU-Pro | **≥ Qwen3.8-27B** trên bộ code và toán; không thua đáng kể ở Việt/Anh; vẫn trong ngân sách train ở mục 4 |

## Owner's stretch aim (2026-12-26)
HumanEval+ > 90% at the end, aimed within one week (by 2027-01-02). Recorded as a stretch aim, not a milestone
gate: current dev 14.1%; 90% is frontier level. Progress toward it is reported with every M2 result.
