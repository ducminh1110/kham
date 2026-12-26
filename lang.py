"""KHẢM language understanding, step 1: word-meaning tiles by random indexing (HDC, no gradient).

Every word has a fixed sparse random index vector (seeded hash: 8 signed positions out of D). Its meaning vector is
the sum of the index vectors of the words around it in running text (window ±W, closer = heavier, frequent context
words down-weighted). Words used in similar contexts get similar vectors (synonyms, related operations), which is
what plain word overlap misses. Learning is one counting pass; adding text only adds to the sums (continual).
The stored model is one sign bit per dimension: D/8 bytes per word, compared by Hamming distance.

  python lang.py build --lang en            -> assets/lang_en.npz
  python lang.py near --lang en remove largest
"""
import argparse, collections, hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["build", "near"])
ap.add_argument("words", nargs="*")
ap.add_argument("--lang", default="en", choices=["en", "vi"])
ap.add_argument("--D", type=int, default=1024)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--window", type=int, default=4)
ap.add_argument("--vocab", type=int, default=40000)
ap.add_argument("--chars", type=int, default=120_000_000)
args = ap.parse_args()
ASSET = Path(__file__).resolve().parent / "assets" / f"lang_{args.lang}.npz"
RAW = Path("/mnt/data/kham/raw/m1")
WORD = {"en": re.compile(r"[a-z]+"),
        "vi": re.compile(r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+")}[args.lang]


def texts():
    import pyarrow.parquet as pq
    n = 0
    f = pq.ParquetFile(RAW / f"wiki_{args.lang}_2.parquet")
    for b in f.iter_batches(columns=["text"], batch_size=2000):
        for t in b.column(0).to_pylist():
            yield t; n += len(t)
            if n > args.chars:
                return
    # code docstrings and identifiers from the licensed tile store tie English words to programming words
    if args.lang == "en":
        import gzip
        lib = json.load(gzip.open(Path(__file__).resolve().parent / "assets" / "funcs.json.gz", "rt"))["tiles"]
        for t in lib:
            yield " ".join(t["k"])


def index_vectors(vocab, D, k):
    P = np.zeros((len(vocab), k), dtype=np.int64); S = np.zeros((len(vocab), k), dtype=np.float32)
    for i, w in enumerate(vocab):
        h = hashlib.sha256(w.encode()).digest()
        r = np.random.default_rng(int.from_bytes(h[:8], "little"))
        P[i] = r.choice(D, k, replace=False); S[i] = r.choice([-1.0, 1.0], k)
    return P, S


def build():
    t0 = time.time()
    cnt = collections.Counter()
    docs = []
    for t in texts():
        ws = WORD.findall(t.lower()); cnt.update(ws); docs.append(ws)
    vocab = [w for w, c in cnt.most_common(args.vocab) if c >= 5]
    vid = {w: i for i, w in enumerate(vocab)}
    V, D, k = len(vocab), args.D, args.k
    P, S = index_vectors(vocab, D, k)
    freq = np.array([cnt[w] for w in vocab], dtype=np.float64)
    cw = (1.0 / np.sqrt(freq / freq.sum() * 1e5 + 1)).astype(np.float32)     # down-weight frequent context words
    C = np.zeros(V * D, dtype=np.float64)
    ids_all = [np.array([vid.get(w, -1) for w in ws], dtype=np.int64) for ws in docs]
    del docs
    buf_i, buf_w = [], []

    def flush():
        if buf_i:
            ii = np.concatenate(buf_i); ww = np.concatenate(buf_w)
            C[:] += np.bincount(ii, weights=ww, minlength=V * D)
            buf_i.clear(); buf_w.clear()

    pending = 0
    for ids in ids_all:
        for o in range(1, args.window + 1):
            for a, b in ((ids[:-o], ids[o:]), (ids[o:], ids[:-o])):
                m = (a >= 0) & (b >= 0)
                c, x = a[m], b[m]
                if not len(c):
                    continue
                wgt = (1.0 / o) * cw[x]
                for j in range(k):
                    buf_i.append(c * D + P[x, j]); buf_w.append(wgt * S[x, j]); pending += len(c)
        if pending > 30_000_000:
            flush(); pending = 0
    flush()
    C = C.reshape(V, D)
    C -= C.mean(axis=0, keepdims=True)                 # remove the shared "any text" direction
    bits = np.packbits(C > 0, axis=1)
    np.savez_compressed(ASSET, vocab=np.array(vocab), bits=bits, freq=freq.astype(np.int64))
    print(json.dumps(dict(lang=args.lang, words=V, D=D, tokens=int(sum(cnt.values())), seconds=round(time.time() - t0),
                          bytes=ASSET.stat().st_size)))


class Lang:
    """Nearest words by Hamming distance between sign vectors."""
    def __init__(self, lang="en"):
        z = np.load(Path(__file__).resolve().parent / "assets" / f"lang_{lang}.npz")
        self.vocab = list(z["vocab"]); self.bits = np.unpackbits(z["bits"], axis=1).astype(bool)
        self.id = {w: i for i, w in enumerate(self.vocab)}; self.D = self.bits.shape[1]

    def sim(self, a, b):
        if a not in self.id or b not in self.id:
            return 0.0
        return 1.0 - 2.0 * np.count_nonzero(self.bits[self.id[a]] ^ self.bits[self.id[b]]) / self.D

    def near(self, w, n=10):
        if w not in self.id:
            return []
        d = np.count_nonzero(self.bits ^ self.bits[self.id[w]], axis=1)
        s = 1.0 - 2.0 * d / self.D
        order = np.argsort(-s)[: n + 1]
        return [(self.vocab[i], round(float(s[i]), 3)) for i in order if self.vocab[i] != w][:n]


if __name__ == "__main__":
    if args.cmd == "build":
        build()
    else:
        L = Lang(args.lang)
        for w in args.words:
            print(w, L.near(w))
