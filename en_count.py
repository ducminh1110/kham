"""KHẢM wake phase for English (D-024): read text once, keep only word co-occurrence counts.
vocab: build targets (30k) / contexts (4k) word lists from local text.  count: stream parquet text (local files or
Hugging Face URLs), lowercase words, count target×context co-occurrences within ±5 words, save as compressed
uint32 matrix. Counts from many runners add up; merge -> PPMI -> SVD gives word vectors that tell the task
readers which words mean nearly the same (remove≈delete, largest≈maximum)."""
import collections, glob, gzip, io, json, os, re, sys, time, urllib.request
import numpy as np

WRE = re.compile(r"[a-z]+")
WIN = 5


def texts_from_parquet(path, col="text", limit_rows=None):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path); n = 0
    for b in pf.iter_batches(batch_size=2000, columns=[col]):
        for t in b.column(0).to_pylist():
            if t:
                yield t
                n += 1
                if limit_rows and n >= limit_rows:
                    return


def build_vocab(out, files, extra_desc_files):
    c = collections.Counter()
    for f in files:
        for t in texts_from_parquet(f, limit_rows=150000):
            c.update(WRE.findall(t.lower()))
    for f in extra_desc_files:
        for l in open(f):
            d = json.loads(l)
            c.update({w: 50 for w in WRE.findall((d.get("desc", "") + " " + d.get("name", "").replace("_", " ")).lower())})
    targets = [w for w, _ in c.most_common(30000)]
    contexts = [w for w, _ in c.most_common(4000)]
    json.dump({"targets": targets, "contexts": contexts}, open(out, "w"))
    print(len(targets), len(contexts))


def count(vocab_f, out, srcs, minutes):
    V = json.load(open(vocab_f)); T = {w: i for i, w in enumerate(V["targets"])}; C = {w: i for i, w in enumerate(V["contexts"])}
    nt, nc = len(T), len(C)
    M = np.zeros(nt * nc, dtype=np.uint32); uni = np.zeros(nt, dtype=np.uint64)
    t_end = time.time() + minutes * 60; ntok = 0; buf_t, buf_c = [], []

    def flush():
        nonlocal buf_t, buf_c
        if not buf_t:
            return
        tt = np.concatenate(buf_t); cc = np.concatenate(buf_c)
        np.add.at(uni, tt[tt >= 0], 1)
        for o in range(1, WIN + 1):
            for a, b in ((tt[:-o], cc[o:]), (tt[o:], cc[:-o])):
                k = (a >= 0) & (b >= 0)
                np.add.at(M, a[k].astype(np.int64) * nc + b[k], 1)
        buf_t, buf_c = [], []

    for src in srcs:
        path = src
        if src.startswith("http"):
            path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "_shard.parquet")
            urllib.request.urlretrieve(src, path)
        n_in_buf = 0
        for t in texts_from_parquet(path):
            ws = WRE.findall(t.lower())
            buf_t.append(np.fromiter((T.get(w, -1) for w in ws), dtype=np.int32, count=len(ws)))
            buf_c.append(np.fromiter((C.get(w, -1) for w in ws), dtype=np.int32, count=len(ws)))
            ntok += len(ws); n_in_buf += len(ws)
            if n_in_buf > 5_000_000:
                flush(); n_in_buf = 0
                print(json.dumps({"tokens": ntok, "src": os.path.basename(src)}), flush=True)
                if time.time() > t_end:
                    break
        flush()
        if src.startswith("http"):
            os.remove(path)
        if time.time() > t_end:
            break
    np.savez_compressed(out, M=M.reshape(nt, nc), uni=uni, tokens=np.array([ntok]))
    print(json.dumps({"done_tokens": ntok}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "vocab":
        build_vocab(sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",") if len(sys.argv) > 4 else [])
    else:
        count(sys.argv[2], sys.argv[3], sys.argv[5:], float(sys.argv[4]))
