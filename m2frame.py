"""KHAM-F2 (owner: "make KHẢM understand the task like the big models"): reading a task description into a
requirement frame. Learned from verified teacher exercises (description + function name -> which code pieces the
solution uses: builtins, methods, operators, comparisons, small constants, loop / comprehension / dict / set nodes;
pieces() from m2wordop). Model: hashed word + word-pair features -> 128-d bag embedding -> one logistic output
per piece (fastText-style; no attention, no transformer, no borrowed weights; trained from scratch on CPU).
frame_score(text, code) = mean log-likelihood of the code's piece pattern under the predicted frame: a program
that uses what the text asks for, and not what it does not ask for, scores higher."""
import collections, gzip, hashlib, json, math, random, re, sys
from pathlib import Path
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from m2wordop import pieces, words as pmi_words

NB = 1 << 20
TOKRE = re.compile(r"[a-z]+|\d+")


def feats(text):
    t = TOKRE.findall(text.lower())
    f = ["w:" + w for w in t] + ["b:%s_%s" % (a, b) for a, b in zip(t, t[1:])]
    return [int(hashlib.blake2b(x.encode(), digest_size=8).hexdigest(), 16) % NB for x in f] or [0]


def load_pairs(roots, exclude):
    ex = set()
    for f in exclude:
        for l in open(f):
            ex.add(json.loads(l)["src"].split("/", 1)[-1])
    out, seen = [], set()
    for r in roots:
        tf = Path(r) / "_tests.jsonl"
        if not tf.exists():
            continue
        for line in open(tf):
            t = json.loads(line)
            if t["file"] in ex or t["file"] in seen:
                continue
            fp = Path(r) / t["file"]
            if not fp.exists():
                continue
            P = pieces(fp.read_text())
            if not P:
                continue
            seen.add(t["file"])
            out.append(dict(text=t["desc"] + " " + t["name"].replace("_", " "), P=P, file=t["file"], code=fp.read_text()))
    return out


class Frame(nn.Module):
    def __init__(self, L, d=128):
        super().__init__()
        self.emb = nn.EmbeddingBag(NB, d, mode="mean")
        self.hid = nn.Sequential(nn.Linear(d, 256), nn.ReLU())
        self.out = nn.Linear(256, L)

    def forward(self, idx, offs):
        return self.out(self.hid(self.emb(idx, offs)))


def batchify(items, labels):
    lab = {p: i for i, p in enumerate(labels)}
    idx, offs, ys = [], [], []
    for it in items:
        offs.append(len(idx)); idx += feats(it["text"])
        y = torch.zeros(len(labels))
        for p in it["P"]:
            if p in lab:
                y[lab[p]] = 1
        ys.append(y)
    return torch.tensor(idx), torch.tensor(offs), torch.stack(ys)


def train(pairs, labels, epochs=6, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    m = Frame(len(labels)); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        random.shuffle(pairs); tot = 0
        for i in range(0, len(pairs), 256):
            idx, offs, y = batchify(pairs[i:i + 256], labels)
            loss = lossf(m(idx, offs), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(y)
        print("epoch", ep, round(tot / len(pairs), 4), flush=True)
    return m


class Reader:
    def __init__(self, path):
        d = torch.load(path, map_location="cpu")
        self.labels = d["labels"]; self.lab = {p: i for i, p in enumerate(self.labels)}
        self.m = Frame(len(self.labels)); self.m.load_state_dict(d["model"]); self.m.eval()
        self._c = {}

    @torch.no_grad()
    def probs(self, text):
        if text not in self._c:
            f = feats(text)
            self._c[text] = torch.sigmoid(self.m(torch.tensor(f), torch.tensor([0])))[0].clamp(1e-4, 1 - 1e-4)
        return self._c[text]

    def set_prior(self, freq):
        self.prior = torch.tensor([min(max(freq.get(q, 0.0), 1e-4), 1 - 1e-4) for q in self.labels])

    def lr(self, text, code):
        """R-0134b: log-likelihood ratio of the code's piece pattern, text-conditioned frame vs label prior."""
        p = self.probs(text); y = torch.zeros(len(self.labels))
        for q in pieces(code):
            if q in self.lab:
                y[self.lab[q]] = 1
        pr = self.prior
        return float((y * (p.log() - pr.log()) + (1 - y) * ((1 - p).log() - (1 - pr).log())).sum())

    def score(self, text, code):
        p = self.probs(text); P = pieces(code)
        y = torch.zeros(len(self.labels))
        for q in P:
            if q in self.lab:
                y[self.lab[q]] = 1
        return float((y * p.log() + (1 - y) * (1 - p).log()).sum())


def main():
    out = sys.argv[1]; excl = sys.argv[2].split(","); roots = sys.argv[3:]
    pairs = load_pairs(roots, excl)
    rnd = random.Random(1); rnd.shuffle(pairs)
    hold = [p for p in pairs if int(hashlib.md5(p["file"].encode()).hexdigest(), 16) % 10 == 0]
    tr = [p for p in pairs if int(hashlib.md5(p["file"].encode()).hexdigest(), 16) % 10 != 0]
    cnt = collections.Counter(q for p in tr for q in p["P"])
    labels = [q for q, c in cnt.most_common() if c >= 30][:400]
    print(json.dumps({"pairs": len(pairs), "train": len(tr), "held": len(hold), "labels": len(labels)}), flush=True)
    m = train(tr, labels)
    torch.save({"labels": labels, "model": m.state_dict()}, out)
    R = Reader(out)
    # PMI baseline built on the training split only (fair comparison)
    cw, cp, cwp = collections.Counter(), collections.Counter(), collections.Counter()
    for p in tr:
        W = pmi_words(p["text"]); cw.update(W); cp.update(p["P"]); cwp.update((w, q) for w in W for q in p["P"])
    n = len(tr); pmi = collections.defaultdict(dict)
    for (w, q), c in cwp.items():
        if c >= 5 and cw[w] >= 10:
            v = math.log(c * n / (cw[w] * cp[q]))
            if v > 0.3:
                pmi[w][q] = v
    def pmi_score(text, code):
        W = pmi_words(text); P = pieces(code)
        return sum(max([pmi[w].get(q, 0) for w in W] or [0]) for q in P) / max(1, len(P))
    # held-out pairwise test: true code vs (a) random other code, (b) hard negative = code of the most similar description
    W = [set(TOKRE.findall(p["text"].lower())) for p in hold]
    res = collections.Counter()
    for i, p in enumerate(hold[:3000]):
        j = rnd.randrange(len(hold))
        while j == i or hold[j]["P"] == p["P"]:
            j = rnd.randrange(len(hold))
        best, bj = -1, None
        for k in rnd.sample(range(len(hold)), 400):
            if k == i or hold[k]["P"] == p["P"]:
                continue
            s = len(W[i] & W[k]) / max(1, len(W[i] | W[k]))
            if s > best:
                best, bj = s, k
        for kind, k in (("rand", j), ("hard", bj)):
            res[kind + "_n"] += 1
            res[kind + "_frame"] += R.score(p["text"], p["code"]) > R.score(p["text"], hold[k]["code"])
            res[kind + "_pmi"] += pmi_score(p["text"], p["code"]) > pmi_score(p["text"], hold[k]["code"])
    print(json.dumps(res))


if __name__ == "__main__":
    main()
