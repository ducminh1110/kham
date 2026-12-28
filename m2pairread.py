"""KHAM-R3 minimal-pair reader (D-024, language first). Learns which words of a task description go with which
small code details, from sandbox-checked minimal pairs (m2pairs.py): the original solution passes the exercise's
asserts, the one-site mutant fails. Model: bilinear count table, no transformer, no gradient through a network:
    s(desc, code) = sum_c n_c(code) * (U[c] + sum_d W[d x c])
d = description words / word pairs / name parts, c = normalized code tokens and token pairs (docstrings removed).
Trained with pairwise logistic loss on s(orig) - s(mut); only tokens that differ matter. Control: U only
(code habits without reading). Split by exercise file (md5 % 10 == 0 held out)."""
import ast, builtins, collections, hashlib, io, json, keyword, math, re, sys, tokenize
import numpy as np

NB = 1 << 22
KEEP = set(dir(builtins)) | set(keyword.kwlist) | {"append", "extend", "insert", "pop", "sort", "reverse", "startswith",
       "endswith", "lower", "upper", "strip", "lstrip", "rstrip", "split", "join", "find", "rfind", "index", "count",
       "replace", "isupper", "islower", "isdigit", "isalpha", "items", "keys", "values", "get", "add", "update"}
WRE = re.compile(r"[a-z]+|\d+")


def h(x):
    return int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "little") % NB


def strip_doc(src):
    try:
        t = ast.parse(src)
    except SyntaxError:
        return src
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and \
                isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return ast.unparse(t)


def code_tokens(src):
    src = strip_doc(src); out = []
    try:
        for tk in tokenize.generate_tokens(io.StringIO(src).readline):
            if tk.type == tokenize.NAME:
                out.append(tk.string if tk.string in KEEP else "ID")
            elif tk.type == tokenize.OP:
                out.append(tk.string)
            elif tk.type == tokenize.NUMBER:
                out.append(tk.string if len(tk.string) <= 2 else "NUM")
            elif tk.type == tokenize.STRING:
                out.append("STR")
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def code_feats(src):
    t = code_tokens(src)
    c = collections.Counter(t)
    c.update("%s %s" % ab for ab in zip(t, t[1:]))
    c.update("%s %s %s" % abc for abc in zip(t, t[1:], t[2:]))
    return c


def desc_feats(text):
    w = WRE.findall(text.lower())
    return sorted(set(["w:" + x for x in w] + ["b:%s_%s" % ab for ab in zip(w, w[1:])] + ["BIAS"]))


class Reader:
    def __init__(self, W=None, U=None):
        self.W = W if W is not None else np.zeros(NB, np.float32)
        self.U = U if U is not None else np.zeros(NB, np.float32)

    def delta(self, d, c_pos, c_neg, use_w=True):
        diff = c_pos.copy(); diff.subtract(c_neg)
        diff = {k: v for k, v in diff.items() if v}
        idx, val = [], []
        for c, v in diff.items():
            idx.append(h("U|" + c) % NB); val.append(v)
            if use_w:
                for x in d:
                    idx.append(h(x + "|" + c)); val.append(v)
        return np.array(idx, np.int64), np.array(val, np.float32)

    def score(self, text, code, use_w=True):
        d = desc_feats(text); s = 0.0
        for c, v in code_feats(code).items():
            s += v * self.U[h("U|" + c) % NB]
            if use_w:
                s += v * sum(self.W[h(x + "|" + c)] for x in d)
        return s


def split_of(f):
    return int(hashlib.md5(f.encode()).hexdigest(), 16) % 10 == 0


def train(pairs, use_w, epochs=4, lr=0.2, l2=1e-6):
    R = Reader(); G = np.full(NB, 1e-3, np.float32); G2 = np.full(NB, 1e-3, np.float32)
    cache = []          # compact: only the code features that differ between the pair (memory: R-0136 OOM)
    for p in pairs:
        cp, cn = code_feats(p["orig"]), code_feats(p["mut"]); cp.subtract(cn)
        diff = collections.Counter({k: v for k, v in cp.items() if v})
        cache.append((desc_feats(p["desc"] + " " + p["name"].replace("_", " ")), diff, collections.Counter()))
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        loss = 0.0
        for i in rng.permutation(len(cache)):
            d, cp, cn = cache[i]
            idx, val = R.delta(d, cp, cn, use_w)
            if not len(idx):
                continue
            wi = idx[len(val) and 0:]
            isU = np.zeros(len(idx), bool)
            # first index of each code feature group is the U feature (see delta)
            j = 0
            per = (len(d) + 1) if use_w else 1
            isU[::per] = True
            z = float(np.dot(np.where(isU, R.U[idx], R.W[idx]), val))
            p = 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))
            loss += -math.log(max(p, 1e-9)); g = (p - 1.0) * val
            uI, uG = idx[isU], g[isU]; wI, wG = idx[~isU], g[~isU]
            G[uI] += uG * uG; R.U[uI] -= lr * (uG + l2 * R.U[uI]) / np.sqrt(G[uI])
            if use_w:
                G2[wI] += wG * wG; R.W[wI] -= lr * (wG + l2 * R.W[wI]) / np.sqrt(G2[wI])
        print(json.dumps({"epoch": ep, "loss": round(loss / len(cache), 4)}), flush=True)
    return R


def acc(R, pairs, use_w):
    ok = collections.Counter(); n = collections.Counter()
    for p in pairs:
        t = p["desc"] + " " + p["name"].replace("_", " ")
        k = p["change"].split(":")[0]
        y = R.score(t, p["orig"], use_w) > R.score(t, p["mut"], use_w)
        ok[k] += y; n[k] += 1; ok["all"] += y; n["all"] += 1
    return {k: round(ok[k] / n[k], 3) for k in n}


if __name__ == "__main__":
    excl = set()
    for f in ("/mnt/data/kham/m2/selfval.jsonl", "/mnt/data/kham/m2/choicetrain.jsonl"):
        for l in open(f):
            excl.add(json.loads(l)["src"].split("/", 1)[-1].split(":")[0])
    P = []
    for f in sys.argv[1:]:
        for l in open(f):
            r = json.loads(l)
            if r["file"] not in excl:
                P.append(r)
    tr = [p for p in P if not split_of(p["file"])]; te = [p for p in P if split_of(p["file"])]
    print(json.dumps({"train": len(tr), "test": len(te), "excluded_files": len(excl)}), flush=True)
    Rc = train(tr, use_w=False, epochs=3)
    print(json.dumps({"control_code_only": acc(Rc, te, False)}), flush=True)
    Rr = train(tr, use_w=True, epochs=4)
    print(json.dumps({"reader": acc(Rr, te, True)}), flush=True)
    np.savez_compressed("/mnt/data/kham/m2/pairread.npz", W=Rr.W, U=Rr.U)
