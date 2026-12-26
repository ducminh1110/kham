"""Training-data dedup (anti-bloat): exact duplicates, then near duplicates by MinHash LSH.
Per bucket at most MAXREP = 256 earlier kept documents are compared (bounds the cost on template pages).

  keep = dedup(texts, threshold=0.8)        # boolean mask, first occurrence wins

Exact: sha1 of the text lowercased with whitespace collapsed. Near: 5-word shingles (crc32), 128 MinHash values,
LSH 32 bands × 4 rows; candidate pairs are verified on the MinHash Jaccard estimate (≥ threshold).
With 32×4, a pair at Jaccard 0.8 becomes a candidate with probability 1-(1-0.8^4)^32 ≈ 1.0; at 0.5, ≈ 0.87, and the
estimate check removes those false candidates.
"""
import hashlib, re, zlib
from collections import defaultdict
import numpy as np

NP, BANDS, ROWS = 128, 32, 4
P = np.uint64((1 << 61) - 1)
_rng = np.random.default_rng(12345)
A = _rng.integers(1, (1 << 61) - 1, NP, dtype=np.int64).astype(np.uint64)
B = _rng.integers(0, (1 << 61) - 1, NP, dtype=np.int64).astype(np.uint64)
_ws = re.compile(r"\s+")


def norm(t):
    return _ws.sub(" ", t.lower()).strip()


def shingles(t, k=5):
    w = norm(t).split(" ")
    if len(w) < k:
        return np.array([zlib.crc32(" ".join(w).encode())], np.uint64)
    return np.unique(np.fromiter((zlib.crc32(" ".join(w[i:i + k]).encode()) for i in range(len(w) - k + 1)),
                                 np.uint64))


def minhash(sh):
    out = np.empty(NP, np.uint64)
    with np.errstate(over="ignore"):
        for c in range(0, len(sh), 4096):      # chunks: (n, 128) at most 4096 rows at a time
            v = ((sh[c:c + 4096, None] * A[None, :] + B[None, :]) % P).min(0)
            out = v if c == 0 else np.minimum(out, v)
    return out


def dedup(texts, threshold=0.8, log=None):
    n = len(texts)
    keep = np.ones(n, bool)
    seen = {}
    for i, t in enumerate(texts):
        h = hashlib.sha1(norm(t).encode()).digest()
        if h in seen:
            keep[i] = False
        else:
            seen[h] = i
    n_exact = int((~keep).sum())
    sig = np.zeros((n, NP), np.uint64)
    for i in np.nonzero(keep)[0]:
        sig[i] = minhash(shingles(texts[i]))
        if log and i % 50_000 == 0:
            log(i, n)
    buckets = defaultdict(list)
    for i in np.nonzero(keep)[0]:
        for b in range(BANDS):
            buckets[(b, sig[i, b * ROWS:(b + 1) * ROWS].tobytes())].append(i)
    # Each bucket: compare a document with the kept documents met before it in that bucket, vectorised.
    # Template-made pages (bot articles) can fill a bucket with thousands of members, so only the last
    # MAXREP kept members are compared; a near duplicate of an older one is usually caught in another band.
    MAXREP = 256
    for members in buckets.values():
        if len(members) < 2:
            continue
        reps = []
        for j in members:
            if not keep[j]:
                continue
            if reps:
                R = np.asarray(reps[-MAXREP:])
                if ((sig[R] == sig[j]).mean(1) >= threshold).any():
                    keep[j] = False
                    continue
            reps.append(j)
    return keep, dict(docs=n, exact_dups=n_exact, near_dups=int((~keep).sum()) - n_exact)


if __name__ == "__main__":
    base = "the quick brown fox jumps over the lazy dog " * 3
    docs = ["Một hai ba bốn năm sáu bảy tám chín mười mười một mười hai " * 5,
            "một  hai ba bốn năm sáu bảy tám chín mười mười một mười hai " * 5,      # exact after normalising
            base + "and then it ran away into the forest far from here today",
            base + "and then it ran away into the forest far from here tonight",       # near duplicate
            "completely different text about python code and numba kernels running on cpus " * 2]
    k, st = dedup(docs)
    print(k.tolist(), st)
    assert k.tolist() == [True, False, True, False, True], k
    print("dedup ok")
