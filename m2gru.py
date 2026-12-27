"""D-016 R2 helper: a small minGRU language model (no attention) over Python functions, trained from scratch.
Generated code is only text here; it is executed only in the bubblewrap sandbox (m2gencheck.py).

  train:  python m2gru.py train --data funcs.ids.npy --vocab 8192 --out ckpt.pt --minutes 150
  sample: python m2gru.py sample --ckpt ckpt.pt --tok tok.json --prompts prompts.jsonl --n 100 --out samples.jsonl
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def g(x):
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def log_g(x):
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


class MinGRU(nn.Module):
    def __init__(self, d, expand=1.5):
        super().__init__()
        h = int(d * expand)
        self.conv = nn.Conv1d(d, d, 4, groups=d, padding=3)
        self.to_hz = nn.Linear(d, 2 * h, bias=False)
        self.out = nn.Linear(h, d, bias=False)

    def forward(self, x):                                    # x: B T d (parallel, log-space scan)
        T = x.shape[1]
        x = self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
        hid, gate = self.to_hz(x).float().chunk(2, dim=-1)
        log_coeffs = -F.softplus(gate)
        log_values = -F.softplus(-gate) + log_g(hid)
        a_star = log_coeffs.cumsum(dim=1)
        h = torch.exp(a_star + torch.logcumsumexp(log_values - a_star, dim=1))
        return self.out(h.to(x.dtype))

    def step(self, x, conv_buf, h):                         # x: B d (one token), sequential inference
        conv_buf = torch.cat([conv_buf[:, 1:], x[:, None]], dim=1)            # B 4 d
        xc = (conv_buf * self.conv.weight[:, 0, :].T[None]).sum(1) + self.conv.bias
        hid, gate = self.to_hz(xc).float().chunk(2, dim=-1)
        z = torch.sigmoid(gate)
        h = (1 - z) * h + z * g(hid)
        return self.out(h.to(x.dtype)), conv_buf, h


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.rnn = MinGRU(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))

    def forward(self, x):
        x = x + self.rnn(self.n1(x))
        return x + self.ff(self.n2(x))


class LM(nn.Module):
    def __init__(self, vocab, d=512, layers=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, prompt_ids, n, max_new, temp, top_p, stop_ids, device):
        """n samples per prompt; feed the prompt token by token (keeps one code path), then sample."""
        B = n; d = self.emb.weight.shape[1]
        st = [(torch.zeros(B, 4, d, device=device), torch.zeros(B, b.rnn.out.in_features, device=device))
              for b in self.blocks]
        def feed(tok):
            x = self.emb(tok)
            for i, b in enumerate(self.blocks):
                y, cb, h = b.rnn.step(b.n1(x), *st[i]); st[i] = (cb, h)
                x = x + y
                x = x + b.ff(b.n2(x))
            return self.head(self.norm(x)).float()
        ids = torch.tensor(prompt_ids, device=device)
        for t in ids[:-1]:
            feed(t.expand(B))
        cur = ids[-1].expand(B).clone(); out = [[] for _ in range(B)]; done = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_new):
            logits = feed(cur) / temp
            p = torch.softmax(logits, -1)
            sp, si = p.sort(-1, descending=True)
            keep = sp.cumsum(-1) - sp < top_p
            sp = sp * keep
            nxt = si.gather(1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)).squeeze(1)
            for j in range(B):
                if not done[j]:
                    out[j].append(int(nxt[j]))
            done |= torch.isin(nxt, torch.tensor(stop_ids, device=device))
            cur = nxt
            if done.all():
                break
        return out


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(a.data, mmap_mode="r")
    n_val = len(data) // 100
    tr, va = data[:-n_val], data[-n_val:]
    torch.manual_seed(a.seed)
    model = LM(a.vocab, a.d, a.layers).to(dev)
    hist0 = []
    if a.resume:
        # warm restart across short GPU sessions (AMD notebooks: ~29 min); weights only, optimizer starts fresh
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict({k: v.float() for k, v in ck["model"].items()}); hist0 = ck.get("hist", [])
        print("resumed", a.resume, "tokens so far", hist0[-1]["tokens"] if hist0 else 0, flush=True)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    rng = np.random.default_rng(a.seed)
    def batch(src):
        ix = rng.integers(0, len(src) - a.ctx - 1, a.batch)
        x = torch.from_numpy(np.stack([src[i:i + a.ctx + 1] for i in ix]).astype(np.int64)).to(dev)
        return x[:, :-1], x[:, 1:]
    t0 = time.time(); step = 0; hist = list(hist0); total = a.minutes * 60
    base_tok = hist0[-1]["tokens"] if hist0 else 0
    def save():
        sd = {k: (v.half() if a.half else v) for k, v in model.state_dict().items()}
        torch.save(dict(model=sd, cfg=dict(vocab=a.vocab, d=a.d, layers=a.layers), hist=hist), a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        lr = a.lr * min(1, step / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, y = batch(tr)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            loss = F.cross_entropy(model(x).float().view(-1, a.vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); step += 1
        if step % 500 == 0:
            model.eval(); vl = []
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                for _ in range(20):
                    vx, vy = batch(va)
                    vl.append(F.cross_entropy(model(vx).float().view(-1, a.vocab), vy.reshape(-1)).item())
            model.train()
            rec = dict(step=step, min=round((time.time() - t0) / 60, 1), train=round(loss.item(), 3),
                       val=round(float(np.mean(vl)), 3), tokens=base_tok + step * a.batch * a.ctx)
            hist.append(rec); print(json.dumps(rec), flush=True)
            save()
    save()
    print("TRAINING DONE", flush=True)


def sample(a):
    from tokenizers import Tokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    model = LM(**ck["cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    tok = Tokenizer.from_file(a.tok)
    stop = [tok.token_to_id("\x00")] if tok.token_to_id("\x00") is not None else [0]
    with open(a.out, "w") as f:
        for line in open(a.prompts):
            p = json.loads(line)
            ids = tok.encode(p["prompt"].rstrip("\n")).ids   # end on the docstring quotes: a lone "\n" token starts a new def in BPE
            torch.manual_seed(a.seed)
            outs = model.generate(ids, a.n, a.max_new, a.temp, a.top_p, stop, dev)
            texts = [tok.decode(o).split("\x00")[0] for o in outs]
            f.write(json.dumps({"task_id": p["task_id"], "completions": texts}) + "\n"); f.flush()
            print(p["task_id"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "sample"])
    ap.add_argument("--data"); ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--d", type=int, default=512); ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3); ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--resume"); ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out")
    ap.add_argument("--ckpt"); ap.add_argument("--tok"); ap.add_argument("--prompts")
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.8); ap.add_argument("--top_p", type=float, default=0.95)
    a = ap.parse_args()
    train(a) if a.mode == "train" else sample(a)
