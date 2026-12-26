"""D-009 option B (R2): a small learned non-transformer code generator for KHẢM.

Model: minGRU stack (Feng et al. 2024, "Were RNNs All We Needed?"): per layer
    z_t = sigmoid(W_z x_t),  h~_t = g(W_h x_t),  h_t = (1 - z_t) * h_{t-1} + z_t * h~_t
z and h~ depend only on the input, so training runs as a parallel log-space scan (no attention, no transformer).
Each block: RMSNorm -> minGRU -> residual, RMSNorm -> MLP -> residual. Inference is a constant-memory recurrence.

Subcommands
  data   build a decontaminated code corpus from the Python stdlib and permissively licensed packages installed in this
         environment, train a byte-level BPE, write train.bin / val.bin (uint16)
  train  train (or resume) for a fixed wall-clock budget on one data shard (several machines = several shards)
  merge  average the weights of several workers (federated averaging), report val loss
  gen    write M2 candidates: sample function bodies for each EvalPlus prompt (sampling only; checking is m2search)
"""
import argparse, glob, io, json, math, os, random, sys, time, tokenize
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["data", "train", "merge", "gen"])
ap.add_argument("--dir", default=os.environ.get("KHAM_LM", "/mnt/data/kham/lm"))
ap.add_argument("--vocab", type=int, default=8192)
ap.add_argument("--d", type=int, default=384)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--init", default="", help="checkpoint to resume from")
ap.add_argument("--out", default="ckpt.pt")
ap.add_argument("--inputs", nargs="*", default=[])
ap.add_argument("--dataset", default="humaneval")
ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--max_new", type=int, default=256)
ap.add_argument("--tag", default="lm")
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
D = Path(args.dir); D.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data
PKGS = ["sympy", "pandas", "scipy", "networkx", "numpy", "nltk", "mpmath", "pygments", "setuptools", "pip", "rich",
        "joblib", "pydantic", "markdown_it", "more_itertools", "toolz", "sortedcontainers", "attr", "click", "jinja2",
        "werkzeug", "flask", "requests", "urllib3", "idna", "packaging", "dateutil", "pytz", "six"]
SEP = "\n<|endoffunc|>\n"


def toks13(src):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def build_data():
    import ast, sysconfig, textwrap, hashlib, numpy as np
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    bad = set()
    for d in (get_human_eval_plus(), get_mbpp_plus()):
        for t in d.values():
            tt = toks13(t["canonical_solution"])
            bad.update(tuple(tt[i:i + 13]) for i in range(len(tt) - 12))
    roots = [Path(sysconfig.get_paths()["stdlib"])]
    site = Path(sysconfig.get_paths()["purelib"])
    roots += [site / p for p in PKGS if (site / p).exists()]
    funcs, seen = [], set(); n_files = n_bad = n_dup = 0
    for r in roots:
        for f in sorted(r.rglob("*.py")):
            if "site-packages" in str(f) and r == roots[0]:
                continue
            try:
                src = f.read_text(errors="replace"); tree = ast.parse(src)
            except (SyntaxError, ValueError, RecursionError, OSError):
                continue
            n_files += 1
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    seg = ast.get_source_segment(src, node)
                    if not seg or len(seg) > 6000 or len(seg) < 40:
                        continue
                    seg = textwrap.dedent(" " * node.col_offset + seg)
                    h = hashlib.sha1(seg.encode()).digest()
                    if h in seen:
                        n_dup += 1; continue
                    seen.add(h)
                    tt = toks13(seg)
                    if any(tuple(tt[i:i + 13]) in bad for i in range(len(tt) - 12)):
                        n_bad += 1; continue
                    funcs.append(seg)
    random.Random(0).shuffle(funcs)
    nval = max(200, len(funcs) // 100)
    val, train = funcs[:nval], funcs[nval:]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=["<|endoffunc|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((f for f in train[:60000]), trainer=tr)
    tok.save(str(D / "tok.json"))
    eof = tok.token_to_id("<|endoffunc|>")
    for name, part in (("train", train), ("val", val)):
        ids = []
        for i in range(0, len(part), 2000):
            for e in tok.encode_batch(part[i:i + 2000]):
                ids += e.ids + [eof]
        np.array(ids, dtype=np.uint16).tofile(D / f"{name}.bin")
    meta = dict(files=n_files, functions=len(funcs), dropped_benchmark_overlap=n_bad, dropped_duplicates=n_dup,
                train_tokens=int(os.path.getsize(D / "train.bin") // 2), val_tokens=int(os.path.getsize(D / "val.bin") // 2),
                roots=[str(r) for r in roots], vocab=args.vocab)
    json.dump(meta, open(D / "meta.json", "w"), indent=1)
    print(json.dumps(meta))


# ---------------------------------------------------------------- model
def model_classes():
    import torch, torch.nn as nn, torch.nn.functional as F

    def log_g(x):            # log of g(x) = x + 0.5 (x >= 0) or sigmoid(x) (x < 0): positive, as in minGRU
        return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))

    def scan(log_coeffs, log_values):       # Heinsen parallel scan in log space
        a_star = torch.cumsum(log_coeffs, dim=1)
        return torch.exp(a_star + torch.logcumsumexp(log_values - a_star, dim=1))

    class RMSNorm(nn.Module):
        def __init__(s, d):
            super().__init__(); s.w = nn.Parameter(torch.ones(d))

        def forward(s, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * s.w

    class MinGRU(nn.Module):
        def __init__(s, d, exp=1.5):
            super().__init__(); h = int(d * exp)
            s.inp = nn.Linear(d, 2 * h, bias=False); s.out = nn.Linear(h, d, bias=False)

        def forward(s, x, h0=None):
            k, hh = s.inp(x).chunk(2, dim=-1)
            if h0 is None and x.shape[1] > 1:
                log_z = -F.softplus(-k); log_1mz = -F.softplus(k)
                h = scan(log_1mz, log_z + log_g(hh))
                return s.out(h), h[:, -1:]
            z = torch.sigmoid(k); ht = torch.where(hh >= 0, hh + 0.5, torch.sigmoid(hh))
            outs = []; h = h0 if h0 is not None else torch.zeros_like(ht[:, :1])
            for t in range(x.shape[1]):
                h = (1 - z[:, t:t + 1]) * h + z[:, t:t + 1] * ht[:, t:t + 1]; outs.append(h)
            h_all = torch.cat(outs, 1)
            return s.out(h_all), h

    class Block(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.n1, s.rnn, s.n2 = RMSNorm(d), MinGRU(d), RMSNorm(d)
            s.mlp = nn.Sequential(nn.Linear(d, 3 * d, bias=False), nn.GELU(), nn.Linear(3 * d, d, bias=False))

        def forward(s, x, h0=None):
            y, h = s.rnn(s.n1(x), h0); x = x + y
            return x + s.mlp(s.n2(x)), h

    class LM(nn.Module):
        def __init__(s, V, d, L):
            super().__init__()
            s.emb = nn.Embedding(V, d); s.blocks = nn.ModuleList(Block(d) for _ in range(L)); s.norm = RMSNorm(d)
            s.head = nn.Linear(d, V, bias=False); s.head.weight = s.emb.weight
            nn.init.normal_(s.emb.weight, std=0.02)

        def forward(s, idx, state=None):
            x = s.emb(idx); new = []
            for i, b in enumerate(s.blocks):
                x, h = b(x, None if state is None else state[i]); new.append(h)
            return s.head(s.norm(x)), new
    return LM


def load_model(path=None):
    import torch
    LM = model_classes()
    if path:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]; m = LM(cfg["vocab"], cfg["d"], cfg["layers"]); m.load_state_dict(ck["model"])
        return m, ck
    cfg = dict(vocab=args.vocab, d=args.d, layers=args.layers)
    return LM(cfg["vocab"], cfg["d"], cfg["layers"]), dict(cfg=cfg, tokens_seen=0, steps=0, opt=None)


def train():
    import numpy as np, torch, torch.nn.functional as F
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = np.memmap(D / "train.bin", dtype=np.uint16, mode="r")
    si, sn = (int(x) for x in args.shard.split("/"))
    lo, hi = len(data) * si // sn, len(data) * (si + 1) // sn
    m, ck = load_model(args.init or None)
    n_par = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    if ck.get("opt") and args.init:
        try:
            opt.load_state_dict(ck["opt"])
        except ValueError:
            pass
    rng = np.random.default_rng(args.seed * 1000 + si + ck["steps"])
    t0 = time.time(); step = 0; seen = 0; ema = None
    print(f"params {n_par/1e6:.1f}M, shard {args.shard} tokens {hi-lo}, start steps {ck['steps']}", flush=True)
    while time.time() - t0 < args.minutes * 60:
        ix = rng.integers(lo, hi - args.ctx - 1, args.batch)
        x = torch.from_numpy(np.stack([data[i:i + args.ctx] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + args.ctx] for i in ix]).astype(np.int64))
        total = ck["steps"] + step
        lr = args.lr * min(1.0, (step + 1) / 30)        # short warm-up each round (fresh optimizer)
        for g in opt.param_groups:
            g["lr"] = lr
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1; seen += x.numel(); ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 20 == 0:
            el = time.time() - t0
            print(f"step {total+1} loss {ema:.3f} tok/s {seen/el:.0f} elapsed {el/60:.1f}m", flush=True)
    # federated averaging resets the optimizer each round, so the optimizer state is not stored (smaller artifacts)
    ck.update(model=m.state_dict(), opt=None, steps=ck["steps"] + step, tokens_seen=ck["tokens_seen"] + seen)
    torch.save(ck, D / args.out)
    print(json.dumps(dict(steps=ck["steps"], tokens_seen=ck["tokens_seen"], loss_ema=ema, tok_per_s=seen / (time.time() - t0))))


def val_loss(m, n=40):
    import numpy as np, torch, torch.nn.functional as F
    data = np.memmap(D / "val.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(0); tot = 0.0
    with torch.no_grad():
        for _ in range(n):
            i = int(rng.integers(0, len(data) - args.ctx - 1))
            x = torch.from_numpy(data[i:i + args.ctx].astype(np.int64))[None]
            y = torch.from_numpy(data[i + 1:i + 1 + args.ctx].astype(np.int64))[None]
            lg, _ = m(x); tot += F.cross_entropy(lg[0], y[0]).item()
    return tot / n


def merge():
    import torch
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.inputs]
    avg = {k: sum(c["model"][k].float() for c in cks) / len(cks) for k in cks[0]["model"]}
    out = dict(cfg=cks[0]["cfg"], model=avg, opt=None, steps=max(c["steps"] for c in cks),
               tokens_seen=sum(c["tokens_seen"] for c in cks))
    LM = model_classes(); m = LM(out["cfg"]["vocab"], out["cfg"]["d"], out["cfg"]["layers"]); m.load_state_dict(avg)
    vl = val_loss(m)
    out["val_loss"] = vl
    torch.save(out, D / args.out)
    print(json.dumps(dict(workers=len(cks), steps=out["steps"], tokens_seen=out["tokens_seen"], val_loss=round(vl, 4),
                          worker_val=[round(val_loss(_m(c)), 4) for c in cks[:2]])))


def _m(c):
    LM = model_classes(); m = LM(c["cfg"]["vocab"], c["cfg"]["d"], c["cfg"]["layers"]); m.load_state_dict(c["model"]); return m


def gen():
    """Sample function bodies for the EvalPlus prompts of one half; writes {tag}_cands.jsonl (task_id, bodies)."""
    import hashlib, torch
    from tokenizers import Tokenizer
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    tok = Tokenizer.from_file(str(D / "tok.json")); eof = tok.token_to_id("<|endoffunc|>")
    m, _ = load_model(args.init); m.eval(); torch.manual_seed(args.seed)
    data = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
    half = lambda k: "dev" if int(hashlib.sha1(k.encode()).hexdigest(), 16) % 2 == 0 else "test"
    items = [(k, t) for k, t in data.items() if args.split == "all" or half(k) == args.split]
    si, sn = (int(x) for x in args.shard.split("/"))
    items = [it for j, it in enumerate(items) if j % sn == si]
    out = open(D / f"{args.tag}_cands.jsonl", "w")
    for k, t in items:
        prompt = t["prompt"].rstrip("\n") + "\n" if args.dataset == "humaneval" else \
            f'def {t["entry_point"]}(*args):\n    """' + t["prompt"].strip().replace('"""', "'''") + '\n    """\n'
        ids = tok.encode(prompt).ids
        bodies = []
        with torch.no_grad():
            x = torch.tensor([ids] * args.n)
            logits, state = m(x[:, :-1])
            last = x[:, -1:]; gen_ids = [[] for _ in range(args.n)]; done = [False] * args.n
            for _ in range(args.max_new):
                lg, state = m(last, state)
                p = torch.softmax(lg[:, -1] / args.temp, -1)
                nxt = torch.multinomial(p, 1)
                for i in range(args.n):
                    if not done[i]:
                        if nxt[i, 0].item() == eof:
                            done[i] = True
                        else:
                            gen_ids[i].append(nxt[i, 0].item())
                last = nxt
                if all(done):
                    break
        for g in gen_ids:
            text = tok.decode(g)
            lines = text.split("\n"); keep = []
            for l in lines:                      # stop at the first new top-level statement
                if keep and l and not l[0].isspace():
                    break
                keep.append(l)
            bodies.append("\n".join(keep).rstrip() + "\n")
        out.write(json.dumps({"task_id": k, "prompt": prompt, "bodies": bodies}) + "\n"); out.flush()
        print(f"{k}: {len(set(bodies))} distinct bodies", flush=True)


{"data": build_data, "train": train, "merge": merge, "gen": gen}[args.cmd]()
