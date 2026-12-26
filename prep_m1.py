"""M1 data: Vietnamese + English + code, held-out sets per domain, bits-per-byte ready.

Sources (DATA.md has licences):
  vi_wiki  Wikipedia vi 20231101, shard 2 of 4 (wikimedia/wikipedia, CC BY-SA 4.0)
  en_wiki  Wikipedia en 20231101, shard 2 of 41 (same)
  vi_news  FineWeb-2 vie_Latn "test" file, rows whose URL is a Vietnamese news site (ODC-By 1.0)
  vi_web   the other rows of that file (train only)
  code     CPython 3.14 standard library, same file split as M0 (PSF 2.0)
Split per document by sha1(domain, id): 1/20 dev, 1/20 test, rest train (code: M0's file split).
Dev and test are capped at ~1.5M characters per domain; train per-domain caps below. Documents left over in
dev/test buckets are dropped, never moved to train.
Contamination (protocol 7.2): every train line containing a 13-gram (tokens) that occurs in any dev or test set
is removed. Tokenizer: byte-level BPE, 16,384, trained on train only. Text is encoded line by line.
Outputs in /mnt/data/kham/data/m1/.
"""
import hashlib, json, os, sys, urllib.parse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup import dedup

R = Path("/mnt/data/kham/raw/m1"); OUT = Path("/mnt/data/kham/data/m1"); OUT.mkdir(parents=True, exist_ok=True)
SRC_PY = Path("/usr/lib/python3.14")
EVAL_CAP = 1_500_000
TRAIN_CAP = {"vi_wiki": 50_000_000, "en_wiki": 50_000_000, "vi_news": 40_000_000, "vi_web": 30_000_000, "code": 10**9}
NEWS = ("vietbao.vn", "thanhnien.vn", "vtc.vn", "baomoi.com", "plo.vn", "nld.com.vn", "voatiengviet.com",
        "vietnamnet.vn", "laodong.vn", "tienphong.vn", "sggp.org.vn", "vov.vn", "vtv.vn", "danviet.vn",
        "dantri.com.vn", "cand.com.vn", "anninhthudo.vn", "vietnamplus.vn", "baotintuc.vn", "tuoitre.vn",
        "vnexpress.net", "zingnews.vn", "znews.vn", "nhandan.vn", "qdnd.vn", "baochinhphu.vn", "nguoiduatin.vn",
        "doisongphapluat.com", "kenh14.vn", "24h.com.vn", "congan.com.vn", "baodautu.vn", "cafef.vn",
        "vneconomy.vn", "vietnamfinance.vn", "baoquocte.vn", "bnews.vn", "baophapluat.vn", "giadinh.net.vn",
        "phapluatplus.vn", "infonet.vn", "soha.vn", "vnmedia.vn", "petrotimes.vn", "kinhtedothi.vn",
        "hanoimoi.com.vn", "nongnghiep.vn", "baogiaothong.vn", "bvhttdl.gov.vn", "vietq.vn")


def is_news(url):
    h = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
    return any(h == d or h.endswith("." + d) for d in NEWS)


def bucket(dom, i):
    h = int(hashlib.sha1(f"{dom}:{i}".encode()).hexdigest(), 16) % 20
    return "test" if h == 0 else "dev" if h == 1 else "train"


docs = {d: {"train": [], "dev": [], "test": []} for d in TRAIN_CAP}
used = {d: {"train": 0, "dev": 0, "test": 0} for d in TRAIN_CAP}


def add(dom, i, text, b=None):
    b = b or bucket(dom, i)
    cap = EVAL_CAP if b != "train" else TRAIN_CAP[dom]
    if used[dom][b] >= cap or not text.strip():
        return
    docs[dom][b].append(text); used[dom][b] += len(text)


def rows(name, cols):
    """Stream rows batch by batch (the English shard is 544M characters)."""
    for bt in pq.ParquetFile(R / name).iter_batches(batch_size=2000, columns=cols):
        yield from bt.to_pylist()


# ---- collect, then drop exact and near duplicates (dedup.py) before any split, so a near copy of an
# evaluation document cannot sit in train; first occurrence wins ----
raw = {d: [] for d in TRAIN_CAP}          # (id, text, forced bucket or None)
n_vi = 0
for row in rows("wiki_vi_2.parquet", ["id", "text"]):
    raw["vi_wiki"].append((row["id"], row["text"], None)); n_vi += len(row["text"])
    if n_vi > 1.3 * (TRAIN_CAP["vi_wiki"] + 2 * EVAL_CAP) * 20 / 18:
        break
n_en = 0
for row in rows("wiki_en_2.parquet", ["id", "text"]):
    raw["en_wiki"].append((row["id"], row["text"], None)); n_en += len(row["text"])
    if n_en > 1.3 * (TRAIN_CAP["en_wiki"] + 2 * EVAL_CAP) * 20 / 18:
        break
for row in rows("fw2_vie_test.parquet", ["id", "url", "text"]):
    if is_news(row["url"]):
        raw["vi_news"].append((row["id"], row["text"], None))
    else:
        raw["vi_web"].append((row["id"], row["text"], "train"))
split_py = json.load(open("/mnt/data/kham/data/pystd/split.json"))["files"]
for b in ("train", "dev", "test"):
    for f in split_py[b]:
        raw["code"].append((f, (SRC_PY / f).read_text(errors="replace"), b))
dedup_stats = {}
for d, items in raw.items():
    if d == "code":     # keep M0's file split: dedup only among train files
        idx = [i for i, x in enumerate(items) if x[2] == "train"]
        k, st = dedup([items[i][1] for i in idx])
        drop = {idx[i] for i in np.nonzero(~k)[0]}
    else:
        k, st = dedup([x[1] for x in items], log=lambda i, n: print(f"  dedup {d} {i}/{n}", flush=True))
        drop = set(np.nonzero(~k)[0].tolist())
    dedup_stats[d] = st
    print(d, "dedup", st, flush=True)
    for i, (doc_id, text, b) in enumerate(items):
        if i not in drop:
            add(d, doc_id, text, b)
del raw
print({d: {b: (len(v), used[d][b]) for b, v in x.items()} for d, x in docs.items()}, flush=True)

# ---- tokenizer on train only, balanced sample ----
def sample(dom, n=10_000_000):
    out, s = [], 0
    for t in docs[dom]["train"]:
        out.append(t); s += len(t)
        if s >= n:
            break
    return out
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=16384, special_tokens=["<|doc|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator([t for d in docs for t in sample(d)], tr)
tok.save(str(OUT / "tok.json"))
DOC = tok.token_to_id("<|doc|>"); assert DOC == 0


def encode(texts):
    """-> tokens (int32), line id per token, doc start offsets."""
    lines, line_doc = [], []
    for di, t in enumerate(texts):
        ls = t.splitlines(keepends=True)
        lines.extend(ls); line_doc.extend([di] * len(ls))
    lens, chunks = [], []
    for c in range(0, len(lines), 20_000):          # small batches: an Encoding object per line is heavy
        enc = tok.encode_batch(lines[c:c + 20_000], add_special_tokens=False)
        ids = [e.ids for e in enc]
        lens.extend(len(x) for x in ids)
        chunks.append(np.fromiter((i for x in ids for i in x), np.int32))
        del enc, ids
    lens = np.array(lens, np.int64)
    toks = np.concatenate(chunks) if chunks else np.zeros(0, np.int32)
    line_of = np.repeat(np.arange(len(lines)), lens)
    return toks, line_of, np.array(line_doc), lens


def grams13(a):
    a = a.astype(np.uint64) + np.uint64(1)
    n = len(a) - 12
    if n <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for i in range(13):
            h = h * np.uint64(1000003) + a[i:i + n]
    return h


def with_docs(toks, line_of, line_doc, keep_line=None):
    """Stream with <|doc|> before every document; optionally drop lines."""
    tok_doc = line_doc[line_of]
    if keep_line is not None:
        m = keep_line[line_of]; toks = toks[m]; tok_doc = tok_doc[m]
    starts = np.r_[True, tok_doc[1:] != tok_doc[:-1]] if len(toks) else np.zeros(0, bool)
    out = np.empty(len(toks) + int(starts.sum()), np.int32)
    idx = np.arange(len(toks)) + np.cumsum(starts)
    out[idx] = toks
    mask = np.ones(len(out), bool); mask[idx] = False
    out[mask] = DOC
    return out


meta = {"eval": {}, "train": {}, "dedup": dedup_stats}
eval_h = []
for d in docs:
    for b in ("dev", "test"):
        t, lo, ld, _ = encode(docs[d][b])
        s = with_docs(t, lo, ld)
        s.astype(np.uint16).tofile(OUT / f"{d}_{b}.bin")
        nbytes = sum(len(x.encode("utf-8")) for x in docs[d][b])
        meta["eval"][f"{d}_{b}"] = dict(docs=len(docs[d][b]), tokens=int(len(s)), bytes=nbytes)
        eval_h.append(grams13(t))
eval_h = np.unique(np.concatenate(eval_h))
print("eval 13-grams", len(eval_h), flush=True)

parts = []
for d in docs:
    t, lo, ld, lens = encode(docs[d]["train"])
    g = grams13(t)
    hit = np.isin(g, eval_h)
    before = float(hit.mean()) if len(hit) else 0.0
    bad_tok = np.zeros(len(t), bool)
    for i in np.nonzero(hit)[0]:
        bad_tok[i:i + 13] = True
    bad_line = np.zeros(len(lens), bool); bad_line[lo[bad_tok]] = True
    s = with_docs(t, lo, ld, ~bad_line)
    after = float(np.isin(grams13(s[s != DOC]), eval_h).mean()) if len(s) > 13 else 0.0
    meta["train"][d] = dict(docs=len(docs[d]["train"]), chars=used[d]["train"], tokens=int(len(s)),
                            lines_removed=int(bad_line.sum()), lines=int(len(lens)),
                            overlap_13gram_before=round(before, 5), overlap_13gram_after=round(after, 6))
    print(d, meta["train"][d], flush=True)
    parts.append(s)
train = np.concatenate(parts)
train.astype(np.uint16).tofile(OUT / "train.bin")
meta["train_tokens"] = int(len(train))
meta["domain_order"] = list(docs)
json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
