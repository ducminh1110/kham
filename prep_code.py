"""M0 data: the CPython standard library (PSF License 2.0), split by file into train / dev / test.

Writes to /mnt/data/kham/data/pystd/: tok.json (8k byte-level BPE trained on train only), train.bin, dev.bin,
test.bin (uint16 tokens, files separated by <|doc|>), split.json, and prints the 13-gram overlap check.
Contamination rule (protocol section 7.2): every train line that contains a 13-gram (in tokens) which also occurs
in dev or test is removed from train. The rate before and after is recorded.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SRC = Path("/usr/lib/python3.14")
OUT = Path("/mnt/data/kham/data/pystd")
OUT.mkdir(parents=True, exist_ok=True)
SKIP = ("/test/", "/tests/", "/idlelib/", "/__pycache__/", "/site-packages/", "/dist-packages/")

files = sorted(p for p in SRC.rglob("*.py") if not any(s in str(p) + "/" for s in SKIP) and "/test" not in str(p.parent) + "/")
split = {"train": [], "dev": [], "test": []}
for p in files:
    h = int(hashlib.sha1(str(p.relative_to(SRC)).encode()).hexdigest(), 16) % 10
    split["train" if h < 8 else "dev" if h == 8 else "test"].append(p)
text = {k: [p.read_text(errors="replace") for p in v] for k, v in split.items()}
print({k: (len(v), sum(map(len, text[k]))) for k, v in split.items()})

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=8192, special_tokens=["<|doc|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(text["train"], tr)
tok.save(str(OUT / "tok.json"))
DOC = tok.token_to_id("<|doc|>")


def enc_lines(docs):
    """List of documents, each a list of token-id lists, one per line (newline kept on the line)."""
    out = []
    for d in docs:
        lines = d.splitlines(keepends=True)
        out.append([tok.encode(l).ids for l in lines])
    return out


enc = {k: enc_lines(v) for k, v in text.items()}


def grams(seq, n=13):
    a = np.asarray(seq, np.int64)
    if len(a) < n:
        return set()
    h = np.zeros(len(a) - n + 1, np.int64)
    for i in range(n):
        h = h * 1000003 + a[i:len(a) - n + 1 + i]
    return set(h.tolist())


def flat(doclines):
    return [t for d in doclines for l in d for t in l + []] if False else [t for l in doclines for t in l]


eval_grams = set()
for k in ("dev", "test"):
    for d in enc[k]:
        eval_grams |= grams(flat(d))

# overlap rate before: share of train 13-grams that occur in eval
before_hit = before_tot = 0
for d in enc["train"]:
    g = grams(flat(d)); before_tot += len(g); before_hit += len(g & eval_grams)

removed_lines = kept_lines = 0
clean = []
for d in enc["train"]:
    keep = []
    for i, l in enumerate(d):
        # the line plus 12 tokens of context on each side, so grams that span line ends are caught too
        prev = [t for x in d[max(0, i - 3):i] for t in x][-12:]
        nxt = [t for x in d[i + 1:i + 4] for t in x][:12]
        window = prev + l + nxt
        a = np.asarray(window, np.int64)
        hit = False
        if len(a) >= 13:
            lo, hi = max(0, len(prev) - 12), len(prev) + len(l)
            for s in range(max(0, len(prev) - 12), min(len(prev) + len(l), len(a) - 12)):
                h = 0
                for t in a[s:s + 13]:
                    h = h * 1000003 + int(t)
                    h = ((h + 2**63) % 2**64) - 2**63
                if h in eval_grams:
                    hit = True
                    break
        if hit:
            removed_lines += 1
        else:
            keep.append(l); kept_lines += 1
    clean.append(keep)

after_hit = after_tot = 0
for d in clean:
    g = grams(flat(d)); after_tot += len(g); after_hit += len(g & eval_grams)


def write(name, docs):
    ids = []
    for d in docs:
        ids.append(DOC)
        ids.extend(flat(d))
    np.array(ids, np.uint16).tofile(OUT / f"{name}.bin")
    return len(ids)


n = {"train": write("train", clean), "dev": write("dev", enc["dev"]), "test": write("test", enc["test"])}
rep = dict(files={k: [str(p.relative_to(SRC)) for p in v] for k, v in split.items()}, tokens=n,
           overlap_13gram_before=round(before_hit / max(before_tot, 1), 5), overlap_13gram_after=round(after_hit / max(after_tot, 1), 5),
           train_lines_removed=removed_lines, train_lines_kept=kept_lines)
json.dump(rep, open(OUT / "split.json", "w"), indent=1)
print({k: v for k, v in rep.items() if k != "files"})
