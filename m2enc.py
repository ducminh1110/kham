"""D-021 learned relation: a dual encoder that scores how well a code tile matches a task description.
Not a transformer: hashed bags of words/bigrams (description) and of code tokens, identifier parts and AST node
types (code) -> EmbeddingBag -> 2-layer MLP -> unit vectors; trained with in-batch contrastive loss (InfoNCE) on
verified teacher exercises (description, code). Self-made validation sources are excluded from training.
  python m2enc.py train MODEL.pt EXCLUDE.jsonl          (CPU, minutes)
  python m2enc.py eval  MODEL.pt LABELED.jsonl TASKS.jsonl   (choice among fitting tiles, m2choice records)"""
import ast, json, math, random, re, sys, zlib
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

NB = 1 << 18
WORD = re.compile(r"[a-z]+|\d+")


def h(s, salt):
    return zlib.crc32((salt + s).encode()) % NB


def desc_feats(text):
    ws = WORD.findall(text.lower())
    return [h(w, "w") for w in ws] + [h(a + " " + b, "b") for a, b in zip(ws, ws[1:])]


def code_feats(code):
    out = []
    toks = re.findall(r"[A-Za-z_]+|\d+|==|!=|<=|>=|//|\*\*|[-+*/%<>\[\]():.,]", code)
    for t in toks:
        out.append(h(t, "t"))
        for p in re.findall(r"[a-z]+", t.lower()):
            out.append(h(p, "p"))
    out += [h(a + " " + b, "tb") for a, b in zip(toks, toks[1:])]
    try:
        for n in ast.walk(ast.parse(code)):
            out.append(h(type(n).__name__, "n"))
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute)):
                out.append(h(getattr(n.func, "id", None) or n.func.attr, "c"))
    except (SyntaxError, ValueError, RecursionError):
        pass
    return out[:3000] or [0]


class Tower(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.emb = nn.EmbeddingBag(NB, d, mode="mean")
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, idx, off):
        x = self.emb(idx, off)
        return F.normalize(x + self.mlp(x), dim=-1)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.d, self.c = Tower(), Tower()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))


def bag(lists):
    off = torch.tensor([0] + [len(x) for x in lists[:-1]]).cumsum(0)
    return torch.tensor([i for x in lists for i in x]), off


def pairs(exclude):
    ex = set()
    if exclude:
        for l in open(exclude):
            ex.add(json.loads(l)["src"].split(":")[0])
    P = []
    for root in sorted(Path("/mnt/data/kham").glob("corpus_*")):
        tf = root / "_tests.jsonl"
        if not tf.exists():
            continue
        for l in open(tf):
            t = json.loads(l)
            if root.name + "/" + t["file"] in ex:
                continue
            f = root / t["file"]
            if f.exists():
                src = f.read_text(errors="replace")
                m = re.search(r"^def " + re.escape(t["name"]) + r"\(.*", src, re.S | re.M)
                if m:
                    code = re.sub(r'"""[\s\S]*?"""', "", m.group(0), count=1)    # the docstring would leak the answer
                    code = re.sub(r"\b" + re.escape(t["name"]) + r"\b", "_tile", code)   # stored tiles are named _tile
                    P.append((desc_feats(t["desc"]), code_feats(code)))
    return P


def train(model_f, exclude, epochs=8, bs=512):
    torch.manual_seed(0); random.seed(0)
    P = pairs(exclude); random.shuffle(P)
    nv = 1000; V, T = P[:nv], P[nv:]
    m = Enc(); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    print(json.dumps({"pairs": len(P)}), flush=True)
    for ep in range(epochs):
        random.shuffle(T); tot = 0
        for i in range(0, len(T) - bs + 1, bs):
            b = T[i:i + bs]
            dv = m.d(*bag([x for x, _ in b])); cv = m.c(*bag([y for _, y in b]))
            s = m.logit_scale.exp() * dv @ cv.T; y = torch.arange(len(b))
            loss = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        with torch.no_grad():
            dv = m.d(*bag([x for x, _ in V])); cv = m.c(*bag([y for _, y in V]))
            r = (dv @ cv.T).argsort(1, descending=True)
            top1 = (r[:, 0] == torch.arange(nv)).float().mean().item()
            top10 = (r[:, :10] == torch.arange(nv)[:, None]).any(1).float().mean().item()
        print(json.dumps({"epoch": ep, "loss": round(tot / max(1, len(T) // bs), 3), "val_top1_of_1000": round(top1, 3),
                          "val_top10": round(top10, 3)}), flush=True)
    torch.save(m.state_dict(), model_f)


def score(m, text, codes):
    with torch.no_grad():
        dv = m.d(*bag([desc_feats(text)])); cv = m.c(*bag([code_feats(c) for c in codes]))
        return (cv @ dv[0]).tolist()


def evaluate(model_f, labeled, tasks):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    m = Enc(); m.load_state_dict(torch.load(model_f)); m.eval()
    T = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks)}
    from m2choice import repo
    n = orc = hyb = enc = mix = 0
    for l in open(labeled):
        r = json.loads(l)
        if not r["fits"]:
            continue
        text = " ".join(T[r["task_id"]]["words"])
        gs = {}
        for f in r["fits"]:
            gs.setdefault(f["sig"], []).append(f)
        G = list(gs.values())
        ag = [len({repo(f["src"]) for f in g}) + sum(f.get("nm", 1) - 1 for f in g) for g in G]
        rk = [min(f["i"] for f in g) for g in G]
        y = [any(f.get("y") for f in g) for g in G]
        sc = score(m, text, [min(g, key=lambda f: f["i"])["code"] for g in G])
        n += 1; orc += any(y)
        hyb += y[max(range(len(G)), key=lambda j: (min(ag[j], 3), -rk[j]))]
        enc += y[max(range(len(G)), key=lambda j: sc[j])]
        mix += y[max(range(len(G)), key=lambda j: (min(ag[j], 3), sc[j]))]
    print(json.dumps({"tasks_with_fits": n, "oracle": orc, "hybrid": hyb, "encoder_only": enc,
                      "hybrid_agree_then_encoder": mix}))


def finetune(model_f, labeled, tasks, out_f, epochs=30):
    """Hard negatives: on self-made TRAINING tasks, fitting tiles that fail hidden tests vs ones that pass."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    m = Enc(); m.load_state_dict(torch.load(model_f))
    T = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks)}
    D = []
    for l in open(labeled):
        r = json.loads(l)
        pos = [f["code"] for f in r["fits"] if f.get("y")]; neg = [f["code"] for f in r["fits"] if not f.get("y")]
        if pos and neg:
            D.append((desc_feats(" ".join(T[r["task_id"]]["words"])), [code_feats(c) for c in pos[:4]], [code_feats(c) for c in neg[:12]]))
    for p in list(m.d.emb.parameters()) + list(m.c.emb.parameters()):
        p.requires_grad_(False)          # only the MLPs move: fast, and less overfitting on few tasks
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    for ep in range(epochs):
        random.shuffle(D); tot = 0
        for d, P, N in D:
            dv = m.d(*bag([d]))[0]; cv = m.c(*bag(P + N))
            s = m.logit_scale.exp() * cv @ dv
            loss = -torch.logsumexp(s[:len(P)], 0) + torch.logsumexp(s, 0)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(json.dumps({"epoch": ep, "tasks": len(D), "loss": round(tot / len(D), 3)}), flush=True)
    torch.save(m.state_dict(), out_f)


if __name__ == "__main__" and sys.argv[1] == "finetune":
    finetune(*sys.argv[2:6])


if __name__ == "__main__" and sys.argv[1] != "finetune":
    {"train": lambda: train(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""),
     "eval": lambda: evaluate(*sys.argv[2:5])}[sys.argv[1]]()
