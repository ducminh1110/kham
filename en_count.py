"""KHẢM wake phase for English (D-024): read text once, keep only word co-occurrence counts.
vocab: build targets (30k) / contexts (4k) word lists from local text.  count: stream parquet text (local files or
Hugging Face URLs), lowercase words, count target×context co-occurrences within ±5 words, save as compressed
uint32 matrix. Counts from many runners add up; merge -> PPMI -> SVD gives word vectors that tell the task
readers which words mean nearly the same (remove≈delete, largest≈maximum)."""
import collections, glob, gzip, hashlib, io, json, os, re, sys, time, urllib.request
import numpy as np

WRE = re.compile(r"[a-z]+")
WIN = 5


NRM = re.compile(r"[^a-z0-9]+")


def fingerprint(t):
    """Same-document fingerprint across corpora: 400 normalized chars from the middle (whole text if short)."""
    z = NRM.sub("", t.lower()); n = len(z)
    w = z[n // 2: n // 2 + 400] if n > 800 else z
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little") >> 1


SKIP_META = [x.split(":", 1) for x in os.environ.get("KHAM_SKIP_META", "").split(";") if ":" in x]


def skip_meta(d):
    m = d.get("meta") or {}
    return any(str(m.get(k)) in v.split(",") for k, v in SKIP_META)


TEXT_COLS = ("text", "complete_text", "content", "raw_content", "body")


def texts_from_parquet(path, col=None, limit_rows=None):
    """Yield documents from parquet, .jsonl, .jsonl.gz or .jsonl.zst. Optional language filter from env
    KHAM_LANG_COL / KHAM_LANG_VAL (e.g. language / English) for multilingual sets."""
    lc, lv = os.environ.get("KHAM_LANG_COL"), os.environ.get("KHAM_LANG_VAL")
    n = 0
    if path.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst", ".json.gz")):
        if path.endswith(".zst"):
            import zstandard
            fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8")
        elif path.endswith(".gz"):
            fh = gzip.open(path, "rt", encoding="utf-8")
        else:
            fh = open(path, encoding="utf-8")
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if lc and str(d.get(lc)) != lv:
                continue
            if SKIP_META and skip_meta(d):
                continue
            t = next((d[c] for c in TEXT_COLS if isinstance(d.get(c), str)), None)
            if t:
                yield t
                n += 1
                if limit_rows and n >= limit_rows:
                    return
        return
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    col = col if col in names else next((c for c in TEXT_COLS if c in names), None)
    if col is None:
        return
    cols = [col] + ([lc] if lc and lc in names else [])
    for b in pf.iter_batches(batch_size=500, columns=cols):
        texts = b.column(0).to_pylist()
        langs = b.column(1).to_pylist() if len(cols) > 1 else None
        for i, t in enumerate(texts):
            if langs is not None and str(langs[i]) != lv:
                continue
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
    seen = np.zeros(0, dtype=np.int64)
    sf = os.environ.get("KHAM_SEEN")
    if sf and os.path.exists(sf):
        # sorted unique int64 array, memory-mapped: processes share the pages (a Python set of 50M ints OOMs a runner)
        seen = np.load(sf, mmap_mode="r")

    def was_seen(fp):
        i = int(np.searchsorted(seen, fp))
        return i < len(seen) and int(seen[i]) == fp
    fps = []; ndup = 0; mine = set()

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
            path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "_shard_" + os.path.basename(src))
            urllib.request.urlretrieve(src, path)
        n_in_buf = 0
        for t in texts_from_parquet(path):
            fp = fingerprint(t)
            if fp in mine or was_seen(fp):
                ndup += 1
                continue
            mine.add(fp); fps.append(fp)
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
    np.savez_compressed(out, M=M.reshape(nt, nc), uni=uni, tokens=np.array([ntok]), fps=np.array(fps, np.uint64))
    print(json.dumps({"done_tokens": ntok, "docs": len(fps), "dups_skipped": ndup}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "vocab":
        build_vocab(sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",") if len(sys.argv) > 4 else [])
    else:
        count(sys.argv[2], sys.argv[3], sys.argv[5:], float(sys.argv[4]))
