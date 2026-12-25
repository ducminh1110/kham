"""E0: what can an 8192-bit vector hold, and how fast is lookup among 1M tiles?

  python kham/e0.py

(a) capacity: bundle k random items, how many of them can be read back (top-k by similarity, 10k-item codebook)
(b) similarity: do the XOR (design's T0/T1) and majority encodings keep nearby contexts nearby?
(c) index: 1M tiles, query noisy copies; recall@1 and microseconds per lookup, with and without multi-probe
"""
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from core import D, W, codebook, tiebreak, hamming, bind_perm_into, add_perm_into, pack_majority, Store, insert, nearest

rng = np.random.default_rng(0)
packed, bits = codebook(10000, seed=1)
tb = tiebreak(1)

print("(a) capacity of one bundled vector (10,000-item codebook)")
for k in (1, 3, 5, 9, 17, 33, 65, 129, 257, 513):
    accs = []
    for trial in range(5):
        items = rng.choice(10000, k, replace=False)
        acc = np.zeros(D, np.int32)
        for s in items:
            acc += bits[s]
        v = np.empty(W, np.uint64); pack_majority(acc, tb, v)
        dist = np.bitwise_count(packed ^ v).sum(1)
        top = np.argpartition(dist, k)[:k]
        accs.append(len(set(top) & set(items)) / k)
    print(f"   k={k:4d}  members recovered {np.mean(accs)*100:5.1f}%")

print("(b) distance between two contexts of n tokens that differ in j tokens (random = 4096)")
for n in (2, 4, 8):
    for j in range(0, n + 1, max(1, n // 4)):
        dx, db = [], []
        for trial in range(20):
            a = rng.choice(10000, n); b = a.copy(); idx = rng.choice(n, j, replace=False); b[idx] = rng.choice(10000, j)
            vx = []; vb = []
            for ctx in (a, b):
                x = np.zeros(W, np.uint64)
                acc = np.zeros(D, np.int32)
                for i, s in enumerate(ctx):
                    bind_perm_into(x, packed, s, i)
                    add_perm_into(acc, bits, s, i, 1)
                m = np.empty(W, np.uint64); pack_majority(acc, tb, m)
                vx.append(x); vb.append(m)
            dx.append(hamming(vx[0], vx[1])); db.append(hamming(vb[0], vb[1]))
        print(f"   n={n} differ={j}:  XOR {np.mean(dx):6.0f}   majority {np.mean(db):6.0f}")

print("(c) LSH index, 1,000,000 tiles, 16 tables x 24 bits")
N = 1_000_000
st = Store(1, N, tables=16, bits=24, bucket_bits=20)
keys = np.frombuffer(rng.bytes(N * W * 8), dtype=np.uint64).reshape(N, W)
t = time.perf_counter()
for i in range(N):
    insert(st.keys, st.heads, st.nxt, st.pos, st.n, 0, keys[i], N)
print(f"   insert: {(time.perf_counter()-t)/N*1e6:.1f} us per tile, store RAM ~{(st.keys.nbytes+st.nxt.nbytes+st.heads.nbytes+st.sym.nbytes+st.cnt.nbytes)/1e9:.2f} GB")
oid = np.empty(8, np.int64); od = np.empty(8, np.int64)
for flip in (0.0, 0.05, 0.10, 0.20, 0.30, 0.43):
    for probes in (0, 24):
        hit, n_q = 0, 300
        qs = rng.choice(N, n_q, replace=False)
        noisy = []
        for qi in qs:
            k = keys[qi].copy()
            fb = rng.choice(D, int(flip * D), replace=False)
            for p in fb:
                k[p >> 6] ^= np.uint64(1) << np.uint64(p & 63)
            noisy.append(k)
        nearest(st.keys, st.heads, st.nxt, st.pos, st.stamp, st.qid, 0, noisy[0], 8, 64, probes, oid, od)
        t = time.perf_counter()
        for qi, k in zip(qs, noisy):
            nearest(st.keys, st.heads, st.nxt, st.pos, st.stamp, st.qid, 0, k, 8, 64, probes, oid, od)
            hit += oid[0] == qi
        us = (time.perf_counter() - t) / n_q * 1e6
        print(f"   distance {int(flip*D):5d} bits ({flip*100:4.1f}%), probes {probes:2d}: recall@1 {hit/n_q*100:5.1f}%   {us:7.1f} us/lookup")
