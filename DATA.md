# DATA

| Set | Source | License | Size | Use |
|---|---|---|---|---|
| Vietnamese chat (data/train.bin, val.bin) | 5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca, bkai-foundation-models/vi-self-chat-sharegpt-format, MrCookieDev/Vietnamese-Chatting-Dataset (Hugging Face) | see each dataset card; recorded at download time in ~/minichat (prepare.py) | 25.5M train / 0.34M val tokens (8k BPE) | X1, X1b exploratory dev |
| Python code | CPython 3.14 standard library, /usr/lib/python3.14 (tests and idlelib excluded) | PSF License 2.0 | ≈10.6 MB | M0 |

13-gram overlap train vs eval: to be filled before each training run.
All KHẢM data, stores and logs live on /mnt/data/kham (80 GB SSD), code in ~/minichat/kham.
