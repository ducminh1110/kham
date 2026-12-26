"""Unit tests for m1lib (run: python kham/test_m1lib.py). Small inputs, brute-force references."""
import os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1lib import KN2, InfGram, suffix_array, dyn_cache
from kn import KN

rng = np.random.default_rng(0)

# suffix array == sorted suffixes
for n in (1, 2, 7, 50, 300):
    s = rng.integers(1, 4, n)
    sa = suffix_array(s)
    ref = sorted(range(n), key=lambda i: list(s[i:]))
    assert list(sa) == ref, (n, list(sa), ref)
print("suffix_array ok")

# ∞-gram == brute force (DOC = 0 splits documents)
train = rng.integers(1, 5, 3000); train[rng.integers(0, 3000, 30)] = 0
query = rng.integers(1, 5, 400); query[[0, 100, 250]] = 0
ig = InfGram(train)
pos = np.arange(1, len(query))
n_, tot_, c_ = ig.query(query, pos, max_n=12, scan_cap=10**9)
docs = []; cur = []
for x in train:
    if x == 0:
        docs.append(cur); cur = []
    else:
        cur.append(int(x))
docs.append(cur)
for qi, t in enumerate(pos):
    if query[t] == 0:
        continue
    best = (0, 0, 0)
    for n in range(1, 13):
        if t - n < 0 or 0 in query[t - n:t]:
            break
        ctx = list(query[t - n:t])
        tot = c = 0
        for d in docs:
            for i in range(len(d) - n):
                if d[i:i + n] == ctx:
                    tot += 1; c += d[i + n] == query[t]
        found = any(d[i:i + n] == ctx for d in docs for i in range(len(d) - n + 1))
        if not found:
            break
        best = (n, tot, c)
    assert (n_[qi], tot_[qi], c_[qi]) == best, (t, (n_[qi], tot_[qi], c_[qi]), best)
print("infgram ok")

# KN2 == kn.KN on real code data (V = 8192)
P = os.environ.get("KHAM_PYSTD", "/mnt/data/kham/data/pystd/")
if not os.path.exists(P + "train.bin"):
    print("KN2 check skipped: no pystd data here"); sys.exit(0)
tr = np.fromfile(P + "train.bin", dtype=np.uint16).astype(np.int64)[:300_000]
ev = np.fromfile(P + "dev.bin", dtype=np.uint16).astype(np.int64)[:20_000]
a, _ = KN(tr, 5).prob(ev, np.arange(8, len(ev)))
b, _ = KN2(tr, 5, V=8192).prob(ev, np.arange(8, len(ev)))
assert np.allclose(a, b, rtol=1e-4), np.abs(a - b).max()
print("KN2 ok", float(-np.log(b).mean()))

# dyn_cache == straightforward Python Witten-Bell (whole stream and per document)
def ref_dyn(ev, lo, hi, base, per_doc, order=4):
    start = 0
    if per_doc:
        start = lo
        while start > 0 and ev[start - 1] != 0:
            start -= 1
    cnt = [defaultdict(Counter) for _ in range(order + 1)]
    out = np.zeros(hi - lo); dstart = start
    for t in range(start, hi):
        if ev[t] == 0:
            if per_doc:
                cnt = [defaultdict(Counter) for _ in range(order + 1)]
            dstart = t + 1
            if t >= lo:
                out[t - lo] = base[t - lo]
            continue
        if t >= lo:
            p = base[t - lo]
            for k in range(1, order + 1):
                if t - k + 1 < dstart:
                    break
                c = cnt[k].get(tuple(ev[t - k + 1:t]))
                if not c:
                    break
                p = (c[ev[t]] + len(c) * p) / (sum(c.values()) + len(c))
            out[t - lo] = p
        for k in range(1, order + 1):
            if t - k + 1 < dstart:
                break
            cnt[k][tuple(ev[t - k + 1:t])][ev[t]] += 1
    return out
base = rng.uniform(0.001, 0.01, 6000)
for per_doc in (True, False):
    x = dyn_cache(ev, 3000, 9000, base, per_doc, 4, 16)
    y = ref_dyn(ev, 3000, 9000, base, per_doc)
    assert np.allclose(x, y), (per_doc, np.abs(x - y).max())
print("dyn_cache ok")
