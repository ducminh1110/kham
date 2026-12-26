"""KHẢM language understanding, step 1: word-meaning tiles by random indexing (HDC, no gradient).

Every word has a fixed sparse random index vector (seeded hash: 8 signed positions out of D). Its meaning vector is
the sum of the index vectors of the words around it in running text (window ±W, closer = heavier, frequent context
words down-weighted). Words used in similar contexts get similar vectors (synonyms, related operations), which is
what plain word overlap misses. Learning is one counting pass; adding text only adds to the sums (continual).
The stored model is one sign bit per dimension: D/8 bytes per word, compared by Hamming distance.

  python lang.py build --lang en            -> assets/lang_en.npz
  python lang.py near --lang en remove largest
"""
import argparse, collections, math, hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["build", "near"])
ap.add_argument("words", nargs="*")
ap.add_argument("--lang", default="en", choices=["en", "vi"])
ap.add_argument("--D", type=int, default=1024)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--window", type=int, default=4)
ap.add_argument("--vocab", type=int, default=30000)
ap.add_argument("--chars", type=int, default=120_000_000)
ap.add_argument("--ctx", type=int, default=10000, help="context words (most frequent)")
ap.add_argument("--skills_chars", type=int, default=0)
ap.add_argument("--eig", type=float, default=0.5, help="SVD eigenvalue weighting power (Levy et al. 2015)")
ap.add_argument("--phrases", type=int, default=0, help="join the top-N syllable pairs into words (vi)")
ap.add_argument("--svd", type=int, default=256, help="SVD rank before SimHash (0 = SimHash of raw PPMI)")
args = ap.parse_args()
ASSET = Path(__file__).resolve().parent / "assets" / f"lang_{args.lang}.npz"
RAW = Path("/mnt/data/kham/raw/m1")
WORD = {"en": re.compile(r"[a-z]+"),
        "vi": re.compile(r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]+")}[args.lang]


def texts():
    import pyarrow.parquet as pq
    n = 0
    if args.lang == "en":
        # programming English first: docstrings and comments of the licensed code corpora (code_english.txt)
        ce = Path("/mnt/data/kham/m2/code_english.txt")
        if ce.exists():
            with open(ce, errors="replace") as f:
                for line in f:
                    n += len(line); yield line
        # skills and prompt-tooling prose (licensed or owner-permitted repos, DATA.md), capped
        sk = Path("/mnt/data/kham/m2/skills_english_dedup.txt")
        if sk.exists() and args.skills_chars:
            m = 0
            with open(sk, errors="replace") as f:
                for line in f:
                    m += len(line); n += len(line); yield line
                    if m > args.skills_chars:
                        break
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
    """Exact co-occurrence counts (target x context window), PPMI weighting, SimHash to D sign bits.
    No gradient: one counting pass, a fixed transform, a fixed random projection."""
    import scipy.sparse as sp
    t0 = time.time()
    cnt = collections.Counter(); docs = []
    for t in texts():
        ws = WORD.findall(t.lower()); cnt.update(ws); docs.append(ws)
    if args.phrases:
        # Vietnamese words are often two syllables (toán học, kế toán): join syllable pairs that occur together far
        # more often than chance (count >= 30, PMI rank), greedily left to right. Counting only.
        bi = collections.Counter()
        for ws in docs:
            bi.update(zip(ws, ws[1:]))
        N = sum(cnt.values())
        FUNC = set("của và là có được các những một trong cho với đã này đó khi thì mà để từ tại theo về như nhưng "
                   "cũng rất sẽ đang bị bởi vào ra lại nên vì hay hoặc nó ông bà họ ở".split())
        sc = sorted(((math.log(c * N / (cnt[a] * cnt[b])) * min(1.0, c / 100), (a, b)) for (a, b), c in bi.items()
                     if c >= 30 and a not in FUNC and b not in FUNC), reverse=True)
        keep = {p for _, p in sc[: args.phrases]}
        del bi
        cnt = collections.Counter(); out = []
        for ws in docs:
            r = []; i = 0
            while i < len(ws):
                if i + 1 < len(ws) and (ws[i], ws[i + 1]) in keep:
                    r.append(ws[i] + "_" + ws[i + 1]); i += 2
                else:
                    r.append(ws[i]); i += 1
            cnt.update(r); out.append(r)
        docs = out
    vocab = [w for w, c in cnt.most_common(args.vocab) if c >= 5]
    vid = {w: i for i, w in enumerate(vocab)}
    V = len(vocab); Cn = min(args.ctx, V)
    M = sp.csr_matrix((V, Cn), dtype=np.float32)
    rows, cols, vals, pending = [], [], [], 0

    def flush():
        nonlocal M
        if rows:
            M = M + sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(V, Cn), dtype=np.float32).tocsr()
            rows.clear(); cols.clear(); vals.clear()

    for ws in docs:
        ids = np.array([vid.get(w, -1) for w in ws], dtype=np.int64)
        for o in range(1, args.window + 1):
            for a, b in ((ids[:-o], ids[o:]), (ids[o:], ids[:-o])):
                m = (a >= 0) & (b >= 0) & (b < Cn)
                if m.any():
                    rows.append(a[m]); cols.append(b[m]); vals.append(np.full(m.sum(), 1.0 / o, np.float32))
                    pending += int(m.sum())
        if pending > 20_000_000:
            flush(); pending = 0
    flush(); del docs
    # PPMI with context-distribution smoothing (alpha 0.75)
    tot = M.sum()
    pw = np.asarray(M.sum(axis=1)).ravel() / tot
    pc = np.asarray(M.sum(axis=0)).ravel() ** 0.75; pc /= pc.sum()
    M = M.tocoo()
    pmi = np.log(np.maximum(M.data / tot, 1e-30) / (pw[M.row] * pc[M.col]))
    keep = pmi > 0
    P = sp.csr_matrix((pmi[keep].astype(np.float32), (M.row[keep], M.col[keep])), shape=(V, Cn))
    if args.svd:
        # truncated SVD of the PPMI matrix (a fixed decomposition of counts, no gradient): denoises sparse rows
        from scipy.sparse.linalg import svds
        U, Sv, _ = svds(P.astype(np.float64), k=args.svd)
        E = (U * Sv ** args.eig).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        R = np.random.default_rng(12345).standard_normal((args.svd, args.D)).astype(np.float32)
        proj = E @ R
    else:
        R = np.random.default_rng(12345).standard_normal((Cn, args.D)).astype(np.float32)
        proj = np.asarray(P @ R)
    bits = np.packbits(proj > 0, axis=1)
    extra = {}
    if args.svd:
        # dense meaning vectors too (int8, one scale per word) for sentence meaning = weighted sum of word vectors
        sc = np.abs(E).max(axis=1, keepdims=True) + 1e-9
        extra = dict(emb=np.round(E / sc * 127).astype(np.int8), emb_scale=sc.astype(np.float32).ravel())
    np.savez_compressed(ASSET, vocab=np.array(vocab), bits=bits, freq=np.array([cnt[w] for w in vocab]), **extra)
    print(json.dumps(dict(lang=args.lang, words=V, contexts=Cn, D=args.D, tokens=int(sum(cnt.values())),
                          nonzero=int(P.nnz), seconds=round(time.time() - t0), bytes=ASSET.stat().st_size)))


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
