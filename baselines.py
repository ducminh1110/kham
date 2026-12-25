"""X1 baselines, scored on exactly the positions KHẢM is scored on:
first --val tokens of data/val.bin, positions t >= 48, assistant tokens only (mask == 1). Loss in nats/token.

  - transformer checkpoints from the CPU runs (ckpt/race_ours.pt = 15 min, ckpt/minichat.pt = 60 min)
  - interpolated absolute-discounting n-gram (orders 1..N), trained on the first K tokens of data/train.bin
"""
import argparse, json, math, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, ".")
from model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--val", type=int, default=100_000)
args = ap.parse_args()
V = 8192
va = np.fromfile("data/val.bin", dtype=np.uint16).astype(np.int64)[: args.val]
vam = np.fromfile("data/val.mask", dtype=np.uint8)[: args.val]
pos = np.array([t for t in range(48, len(va)) if vam[t]])
out = {}


def transformer(path):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    m = GPT(V, a["d"], a["layers"], a["heads"], a["ctx"], ours=a["arch"] == "ours")
    m.load_state_dict(ck["model"]); m.eval()
    ctx, half = a["ctx"], a["ctx"] // 2
    loss = np.full(len(va), np.nan)
    torch.set_num_threads(4)
    starts = list(range(0, len(va) - 1, half))
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            batch = [s for s in starts[b:b + 32]]
            xs = [va[s:s + ctx] for s in batch]
            n = min(len(x) for x in xs)
            x = torch.tensor(np.stack([q[:n] for q in xs]))
            lp = F.log_softmax(m(x[:, :-1]).float(), -1)
            nll = -lp.gather(-1, x[:, 1:, None])[..., 0].numpy()
            for row, s in enumerate(batch):
                lo = 0 if s == 0 else half - 1
                for j in range(lo, n - 1):
                    loss[s + j + 1] = nll[row, j]
    return float(np.nanmean(loss[pos]))


def ngram(K, N, d=0.75):
    tr = np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64)[: int(K)]
    p = (np.bincount(tr, minlength=V) + 1.0) / (len(tr) + V)
    prob = p[va[pos]]
    for n in range(2, N + 1):
        # context = previous n-1 tokens, packed 13 bits each (exact for n <= 4: 3x13 context + 13 token bits)
        def ctx_ids(arr, idx):
            h = np.zeros(len(idx), np.int64)
            for k in range(1, n):
                h = h * V + arr[idx - k]
            return h
        ti = np.arange(n - 1, len(tr))
        h_tr = ctx_ids(tr, ti)
        hw_tr = h_tr * V + tr[ti]
        uh, ch = np.unique(h_tr, return_counts=True)
        uhw, chw = np.unique(hw_tr, return_counts=True)
        types = np.unique(uhw // V, return_counts=True)  # distinct next tokens per context
        h_ev = ctx_ids(va, pos)
        hw_ev = h_ev * V + va[pos]
        i = np.clip(np.searchsorted(uh, h_ev), 0, len(uh) - 1); c_h = np.where(uh[i] == h_ev, ch[i], 0)
        j = np.clip(np.searchsorted(uhw, hw_ev), 0, len(uhw) - 1); c_hw = np.where(uhw[j] == hw_ev, chw[j], 0)
        k = np.clip(np.searchsorted(types[0], h_ev), 0, len(types[0]) - 1); T = np.where(types[0][k] == h_ev, types[1][k], 0)
        seen = c_h > 0
        prob = np.where(seen, (np.maximum(c_hw - d, 0) + d * T * prob) / np.maximum(c_h, 1), prob)
    return float(-np.log(prob).mean())


t0 = time.time()
for name, path in (("transformer 15 min (0.39M tok)", "ckpt/race_ours.pt"), ("transformer 60 min (2.44M tok)", "ckpt/minichat.pt")):
    out[name] = round(transformer(path), 3)
    print(name, out[name], flush=True)
for K in (250e3, 500e3, 1e6, 2.44e6, 8e6, 25e6):
    for N in (3, 4):
        t = time.time()
        out[f"ngram order {N}, {K/1e6:g}M tok"] = v = round(ngram(K, N), 3)
        print(f"ngram order {N}, {K/1e6:g}M tok: {v}  ({time.time()-t:.0f}s)", flush=True)
json.dump(dict(positions=int(len(pos)), nats=out), open("/mnt/data/kham/logs/kham_baselines.json", "w"), indent=1)
