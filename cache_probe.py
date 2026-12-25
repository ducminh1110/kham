"""Exploratory (dev only, R0): KN5 + a document cache, the classic fix for code's local repetition.

p = (1 - λ1 - λ2) p_KN5 + λ1 p_uni-cache + λ2 p_bi-cache
uni-cache: frequency of the token among the previous tokens of the same file (up to --window)
bi-cache : frequency of the token after the same previous token, within the same file
λ chosen by grid on the dev fit slice (second half), scored on the first half, like X1b. Test split unread.
"""
import sys, os, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kn import KN

P = "/mnt/data/kham/data/pystd/"
DOC = 0  # <|doc|> is the first special token
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)
half = len(ev) // 2
kn = KN(tr, 5)


def caches(lo, hi, window=2000):
    pos = np.arange(lo, hi)
    pk, _ = kn.prob(ev, pos)
    pu = np.zeros(len(pos)); pb = np.zeros(len(pos)); hu = np.zeros(len(pos), bool); hb = np.zeros(len(pos), bool)
    start = lo
    while start > 0 and ev[start - 1] != DOC:
        start -= 1
    from collections import Counter, defaultdict
    uni = Counter(); bi = defaultdict(Counter); hist = []
    for t in range(start, hi):
        if ev[t] == DOC:
            uni.clear(); bi.clear(); hist = []
        if t >= lo:
            i = t - lo
            n = len(hist)
            if n:
                pu[i] = uni[ev[t]] / n; hu[i] = True
                c = bi[ev[t - 1]]
                tot = sum(c.values())
                if tot:
                    pb[i] = c[ev[t]] / tot; hb[i] = True
        if ev[t] != DOC:
            uni[ev[t]] += 1
            if hist:
                bi[ev[t - 1]][ev[t]] += 1
            hist.append(ev[t])
            if len(hist) > window:
                old = hist.pop(0); uni[old] -= 1
    return pk, pu, pb, hu, hb


fitS = caches(half + 48, len(ev))
scoS = caches(48, half)
G = np.linspace(0, 0.6, 13)


def loss(S, l1, l2):
    pk, pu, pb, hu, hb = S
    a = np.where(hu, l1, 0.0); b = np.where(hb, l2, 0.0)
    return float(-np.log((1 - a - b) * pk + a * pu + b * pb).mean())


best = min(((loss(fitS, a, b), a, b) for a, b in itertools.product(G, G) if a + b < 0.9))
res = dict(kn5=round(loss(scoS, 0, 0), 4), kn5_cache=round(loss(scoS, best[1], best[2]), 4), lam_uni=best[1], lam_bi=best[2])
res["gain"] = round(res["kn5"] - res["kn5_cache"], 4)
print(res)
json.dump(res, open("/mnt/data/kham/logs/cache_probe_py.json", "w"), indent=1)
