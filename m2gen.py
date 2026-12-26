"""M2 starting point: KHẢM writes Python functions (EvalPlus HumanEval+ / MBPP+), honest baseline.

Generator: KN5 (KN2 from m1lib) over code tokens + a document cache (orders 1-3 over prompt + text generated so
far, Witten-Bell style), sampled with temperature and top-p, token by token, until the function body ends.
Search with verification: N samples per task; each is run in a bubblewrap sandbox (no network, read-only file
system, time limit) against the examples written in the prompt itself (doctest lines '>>> call' + expected
output, or MBPP's single test line in the prompt). The first sample that passes them is the answer; otherwise the
most frequent sample. Hidden EvalPlus tests are never read here.

  python kham/m2gen.py --dataset humaneval --n 10 --tag m2_he_base
Output: /mnt/data/kham/m2/{tag}.jsonl (EvalPlus samples format) + {tag}_meta.json
"""
import argparse, collections, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1lib import KN2, M

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="humaneval", choices=["humaneval", "mbpp"])
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--max_new", type=int, default=200)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--tag", required=True)
args = ap.parse_args()
OUT = Path("/mnt/data/kham/m2"); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)

tok = Tokenizer.from_file("/mnt/data/kham/data/m1/tok.json")
V = tok.get_vocab_size()
SRC = Path("/usr/lib/python3.14")
files = json.load(open("/mnt/data/kham/data/pystd/split.json"))["files"]["train"]
ids = []
for f in files:
    ids += tok.encode((SRC / f).read_text(errors="replace")).ids + [0]
code = np.array(ids, np.int64)
t0 = time.time()
kn = KN2(code, 5, V=V)
print(f"code tokens {len(code)}, KN5 built {time.time()-t0:.0f}s", flush=True)
ALLW = np.arange(V, dtype=np.uint64) + np.uint64(1)


def _mix(h):
    return h ^ (h >> np.uint64(29))


def ctx_hash(ctx, k):
    """hash of the last k tokens of ctx (same as m1lib._kgh at the last position)."""
    h = np.uint64(0)
    with np.errstate(over="ignore"):
        for i in range(k):
            sh = np.uint64(ctx[-1 - i] + 1) if i < len(ctx) else np.uint64(0)
            h = _mix(h * M + sh)
    return h


def kn_dist(ctx):
    p = np.full(V, 1.0 / V)
    with np.errstate(over="ignore"):
        for k in range(1, kn.order + 1):
            L = kn.lv[k - 1]
            # hash of (ctx[-(k-1):] + w) for every w: i = 0 is w, then ctx[-1], ctx[-2], ...
            h = _mix(np.uint64(0) * M + ALLW)
            for i in range(1, k):
                sh = np.uint64(ctx[-i] + 1) if i <= len(ctx) else np.uint64(0)
                h = _mix(h * M + sh)
            c = kn._look(L["g"], L["cnt"], h)
            ch = np.array([ctx_hash(ctx, k - 1) if k > 1 else np.uint64(0)])
            tot = float(kn._look(L["ctx"], L["tot"], ch)[0]); gnum = float(kn._look(L["ctx"], L["gnum"], ch)[0])
            if tot > 0:
                d = L["D"][np.minimum(c, 3).astype(int)]
                p = (np.maximum(c - d, 0) + gnum * p) / tot
    return p / p.sum()


def cache_dist(seq, p):
    """Witten-Bell recursion over the current document (orders 1..3), on top of p."""
    for k in (1, 2, 3):
        if len(seq) < k:
            break
        key = tuple(seq[-k:]) if k else ()
        cnt = collections.Counter(seq[i + k] for i in range(len(seq) - k) if tuple(seq[i:i + k]) == key)
        n = sum(cnt.values())
        if n == 0:
            continue
        typ = len(cnt); lam = n / (n + typ)
        q = np.zeros(V)
        for w, c in cnt.items():
            q[w] = c / n
        p = lam * q + (1 - lam) * p
    return p


def sample_next(seq):
    p = cache_dist(seq, kn_dist(seq))
    p[0] = 0
    p = p ** (1.0 / args.temp); p /= p.sum()
    o = np.argsort(-p); cs = np.cumsum(p[o]); keep = o[: int(np.searchsorted(cs, args.top_p)) + 1]
    q = p[keep] / p[keep].sum()
    return int(rng.choice(keep, p=q))


def generate(prompt):
    """Token healing: the prompt's trailing newline is dropped from the context and regenerated, because the BPE
    joins newline + indentation into one token that never appears split as in the raw prompt."""
    base = prompt.rstrip("\n")
    seq = tok.encode(base).ids
    start = len(seq); text = ""
    for _ in range(args.max_new):
        seq.append(sample_next(seq))
        text = tok.decode(seq[start:])
        lines = text.split("\n")
        # stop when a new top-level statement begins after some body was written
        if len(lines) > 1 and any(l.strip() for l in lines[:-1]) and lines[-1] and not lines[-1][0].isspace():
            text = "\n".join(lines[:-1]); break
    body = text.lstrip("\n")
    first = next((l for l in body.split("\n") if l.strip()), "")
    if not first[:1].isspace():
        return None                      # no indented body: invalid sample
    return "\n" + body.rstrip() + "\n"     # appended to prompt.rstrip("\n")


def examples(prompt, entry):
    """(call, expected) pairs from doctest lines in the prompt."""
    ex = []
    lines = prompt.split("\n")
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith(">>>") and entry in s and i + 1 < len(lines):
            exp = lines[i + 1].strip()
            if exp and not exp.startswith(">>>") and not exp.startswith('"""'):
                ex.append((s[3:].strip(), exp))
        m = re.match(r"assert (.+?)\s*==\s*(.+)$", s)
        if m and entry in m.group(1):
            ex.append((m.group(1), m.group(2)))
    return ex


def check(code_text, ex, timeout=5):
    """Run in a sandbox: no network, read-only FS, private /tmp, time limit. True if every example holds."""
    if not ex:
        return None
    body = code_text + "\n\nimport sys\nok = True\n"
    for call, exp in ex:
        body += f"try:\n    ok = ok and ({call}) == ({exp})\nexcept Exception:\n    ok = False\n"
    body += "sys.exit(0 if ok else 1)\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir="/dev/shm", delete=False) as f:
        f.write(body); path = f.name
    try:
        r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                            "--unshare-net", "--unshare-pid", "--die-with-parent",
                            "/usr/bin/timeout", str(timeout), sys.executable, "-I", path],
                           capture_output=True, timeout=timeout + 5)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


from evalplus.data import get_human_eval_plus, get_mbpp_plus
data = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
tasks = list(data.items())[: args.limit or None]
out = open(OUT / f"{args.tag}.jsonl", "w")
stats = dict(tasks=0, with_examples=0, verified=0, gen_s=0.0)
for tid, t in tasks:
    prompt = t["prompt"]
    ex = examples(prompt, t["entry_point"])
    t1 = time.time()
    samples = []
    for _ in range(args.n * 3):
        g = generate(prompt)
        if g is not None:
            samples.append(g)
        if len(samples) >= args.n:
            break
    stats["invalid"] = stats.get("invalid", 0) + 0
    head = prompt.rstrip("\n")
    if not samples:
        samples = ["\n    pass\n"]
    stats["gen_s"] += time.time() - t1
    pick = None
    if ex:
        stats["with_examples"] += 1
        for s in samples:
            if check(head + s, ex):
                pick = s; stats["verified"] += 1; break
    if pick is None:
        pick = collections.Counter(samples).most_common(1)[0][0]
    out.write(json.dumps({"task_id": tid, "solution": head + pick}) + "\n"); out.flush()
    stats["tasks"] += 1
    print(f"{tid}: examples {len(ex)} verified {bool(ex) and check(head + pick, ex)} samples {len(samples)} "
          f"{stats['gen_s']/stats['tasks']:.1f}s/task", flush=True)
stats["args"] = vars(args); stats["code_train_tokens"] = int(len(code))
json.dump(stats, open(OUT / f"{args.tag}_meta.json", "w"), indent=1)
print(json.dumps(stats))
