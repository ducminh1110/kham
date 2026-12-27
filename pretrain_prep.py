"""D-019: pretraining tokens for the R2 generator from permissively licensed Python (codeparrot/github-code-clean,
Apache-2.0 dataset card; per-file licence kept only if MIT / Apache-2.0 / BSD / ISC / Unlicense / CC0).
Benchmark decontamination: files sharing a 13-token window with any HumanEval+/MBPP+ prompt or canonical solution
are dropped, as are files that name the benchmarks (m2decon.is_benchmark on the path is not available here, so the
text is checked for 'HumanEval' / 'MBPP' / 'mbpp').
python pretrain_prep.py OUTDIR SHARD  ->  OUTDIR/ids_XXXXX.npy (uint16, files separated by the \\x00 token)"""
import io, json, os, sys, tokenize, urllib.request

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

KEEP = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
URL = "https://huggingface.co/datasets/codeparrot/github-code-clean/resolve/main/data/train-{:05d}-of-00880.parquet"


def toks(s):
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(s).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
    except Exception:
        return s.split()


BAD = set()
for f in Path.home().joinpath(".cache/evalplus").glob("*.jsonl"):
    for line in open(f):
        t = json.loads(line)
        for txt in (t["prompt"], t["canonical_solution"]):
            tt = toks(txt)
            BAD.update(tuple(tt[i:i + 13]) for i in range(len(tt) - 12))


def clean(code):
    if len(code) > 60000 or "HumanEval" in code or "MBPP" in code or "mbpp" in code:
        return None
    tt = toks(code)
    for i in range(len(tt) - 12):
        if tuple(tt[i:i + 13]) in BAD:
            return None
    return code


def shard(args):
    out, i = args
    dst = Path(out) / f"ids_{i:05d}.npy"
    if dst.exists():
        return i, "skip"
    raw = Path(out) / f"raw_{i:05d}.parquet"
    urllib.request.urlretrieve(URL.format(i), raw)
    # stream in record batches: the whole table as Python strings took ~4 GB (OOM next to other services)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["KHAM_TOK"]); sep = tok.token_to_id("\x00")
    st = dict(files=0, leak=0)
    parts = []
    for rb in pq.ParquetFile(raw).iter_batches(batch_size=2000, columns=["code", "language", "license"]):
        d = rb.to_pydict()
        good = []
        for c, l, li in zip(d["code"], d["language"], d["license"]):
            if l != "Python" or li not in KEEP:
                continue
            st["files"] += 1
            c2 = clean(c)
            if c2 is None:
                st["leak"] += 1
            else:
                good.append(c2)
        for enc in tok.encode_batch(good):
            parts.append(np.array(enc.ids + [sep], dtype=np.uint16))
        del d, good
    raw.unlink()
    ids = np.concatenate(parts) if parts else np.zeros(0, np.uint16)
    np.save(dst, np.array(ids, dtype=np.uint16))
    st["tokens"] = len(ids)
    return i, st


if __name__ == "__main__":
    # one process per shard (run several with xargs -P); the multiprocessing pool hung here
    out, i = sys.argv[1], int(sys.argv[2])
    Path(out).mkdir(parents=True, exist_ok=True)
    print(i, shard((out, i)), flush=True)
