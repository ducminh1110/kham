"""Learned tile choice (N1 / survey idea 1), trained only on self-made exercises (m2selfval.py), never on benchmarks.

  python m2choice.py label TASKS.jsonl FITS.jsonl OUT.jsonl     # run every fitting tile on the hidden pairs (bubblewrap)
  python m2choice.py train TRAIN_LABELED.jsonl W.json           # listwise softmax over behaviour groups (numpy)
  python m2choice.py eval  VAL_LABELED.jsonl W.json             # pick accuracy vs the hybrid rule (R-0075)

A group = fitting tiles with the same behaviour key; it is correct when its tiles pass every hidden pair.
Features are generic (no task-specific rules): agreement across sources, word rank, robustness on mutated inputs,
code size, overlap between task words and the tile's own name/docstring words.
"""
import json, math, os, re, subprocess, sys, tempfile
from pathlib import Path

W_RE = re.compile(r"[a-z]+")
STOP = set("the a an of to and or in is are be for with that this return returns given list string number".split())

RUNNER = r'''
import json, sys, math, signal
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try: return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
        except TypeError: return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
def to(*_): raise TimeoutError
signal.signal(signal.SIGALRM, to)
jobs = json.load(open(sys.argv[1])); out = {}
for j in jobs:
    ok = False
    try:
        signal.alarm(3); g = {}
        exec("import math, collections, functools, itertools, re, string, operator, heapq, bisect\n" + j["code"], g)
        f = g["_tile"]
        ok = all(same(json.loads(json.dumps(f(*a), default=repr)), o) for a, o in j["hidden"])
    except BaseException:
        ok = False
    finally:
        signal.alarm(0)
    out[j["id"]] = ok
print(json.dumps(out))
'''


def sandbox_run(jobs):
    res = {}
    os.makedirs("/mnt/data/kham/sbx", exist_ok=True)
    for c in range(0, len(jobs), 300):
        with tempfile.TemporaryDirectory(dir="/mnt/data/kham/sbx") as d:
            Path(d, "r.py").write_text(RUNNER); json.dump(jobs[c:c + 300], open(Path(d, "j.json"), "w"))
            cmd = ["bwrap", "--ro-bind", "/", "/", "--bind", d, d, "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--unshare-net", "--unshare-pid", "--die-with-parent", "prlimit", "--as=1073741824", "--",
                   sys.executable, "-I", "-S", d + "/r.py", d + "/j.json"]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=1500, start_new_session=True, text=True)
                res.update(json.loads(r.stdout.strip().splitlines()[-1]))
            except Exception as e:
                print("chunk failed", c, str(e)[:80], flush=True)
    return res


def repo(src):
    r = src.split("/")[0].split(":")[0]
    return src.split(":")[0] if r.startswith(("corpus_invent", "corpus_distill")) else r


def words(s):
    return {w for w in W_RE.findall(s.lower()) if w not in STOP and len(w) > 2}


def tile_words(code):
    m = re.search(r'"""(.*?)"""', code, re.S)
    name = re.findall(r"def (\w+)", code)
    txt = (m.group(1) if m else "") + " " + " ".join(n.replace("_", " ") for n in name)
    return words(txt)


def label(tasks_f, fits_f, out_f):
    tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks_f)}
    recs = [json.loads(l) for l in open(fits_f)]
    jobs = []
    for ri, r in enumerate(recs):
        t = tasks.get(r["task_id"])
        if not t:
            continue
        for fi, f in enumerate(r["fits"]):
            jobs.append(dict(id=f"{ri}:{fi}", code=f["code"], hidden=t["hidden"]))
    res = sandbox_run(jobs)
    with open(out_f, "w") as g:
        for ri, r in enumerate(recs):
            t = tasks.get(r["task_id"])
            if not t:
                continue
            for fi, f in enumerate(r["fits"]):
                f["y"] = bool(res.get(f"{ri}:{fi}", False))
            r["text"] = " ".join(t["words"])
            g.write(json.dumps(r) + "\n")
    print(json.dumps({"tasks": len(recs), "fits": len(jobs), "correct_fits": sum(res.values())}))


FEATS = ["agree", "agree_cap3", "size", "rank", "logrank", "first", "crash", "tchange", "const", "ec", "codelen",
         "overlap", "overlap_frac", "ngroups_inv"]


def groups_of(r):
    gs = {}
    for f in r["fits"]:
        gs.setdefault(f["sig"], []).append(f)
    tw = words(r.get("text", ""))
    out = []
    ranks = sorted({min(f["i"] for f in g) for g in gs.values()})
    for g in gs.values():
        ag = len({repo(f["src"]) for f in g}) + sum(f.get("nm", 1) - 1 for f in g)
        rk = min(f["i"] for f in g)
        best = min(g, key=lambda f: f["i"])
        ow = tile_words(best["code"]); ov = len(tw & ow)
        x = dict(agree=math.log1p(ag), agree_cap3=min(ag, 3), size=math.log1p(len(g)), rank=ranks.index(rk) / 10,
                 logrank=math.log1p(rk), first=float(ranks.index(rk) == 0),
                 crash=min(f["c"] for f in g), tchange=min(f["t"] for f in g), const=float(all(f["cb"] for f in g)),
                 ec=min(f["ec"] for f in g) if isinstance(g[0]["ec"], (int, float)) else 0.0,
                 codelen=math.log1p(len(best["code"])) / 5, overlap=math.log1p(ov),
                 overlap_frac=ov / max(1, len(tw)), ngroups_inv=1 / len(gs))
        out.append(([x[k] for k in FEATS], any(f.get("y") for f in g), ag, rk))
    return out


def hybrid_pick(gs):
    return max(range(len(gs)), key=lambda j: (min(gs[j][2], 3), -gs[j][3]))


def train(f, wf, epochs=2000, lr=0.1, l2=1e-3):
    import numpy as np
    data = []
    for l in open(f):
        gs = groups_of(json.loads(l))
        if any(y for _, y, _, _ in gs) and not all(y for _, y, _, _ in gs):      # only tasks where choice matters
            data.append((np.array([x for x, _, _, _ in gs]), np.array([float(y) for _, y, _, _ in gs])))
    w = np.zeros(len(FEATS))
    for ep in range(epochs):
        gw = np.zeros_like(w)
        for X, y in data:
            s = X @ w; p = np.exp(s - s.max()); p /= p.sum()
            t = y / y.sum()
            gw += X.T @ (p - t)
        w -= lr * (gw / len(data) + l2 * w)
    json.dump({"feats": FEATS, "w": [round(float(v), 4) for v in w], "tasks": len(data)}, open(wf, "w"), indent=1)
    print(json.dumps({"train_tasks_where_choice_matters": len(data), "w": dict(zip(FEATS, [round(float(v), 3) for v in w]))}))


def evaluate(f, wf):
    W = json.load(open(wf))["w"]
    n = h = m = orc = 0
    for l in open(f):
        gs = groups_of(json.loads(l))
        if not gs:
            continue
        n += 1; orc += any(y for _, y, _, _ in gs)
        h += gs[hybrid_pick(gs)][1]
        m += gs[max(range(len(gs)), key=lambda j: sum(a * b for a, b in zip(W, gs[j][0])))][1]
    print(json.dumps({"tasks_with_fits": n, "oracle": orc, "hybrid": h, "learned": m}))


if __name__ == "__main__":
    {"label": lambda: label(*sys.argv[2:5]), "train": lambda: train(*sys.argv[2:4]),
     "eval": lambda: evaluate(*sys.argv[2:4])}[sys.argv[1]]()
