"""R-0146 (survey method 2, Ellis & Gulwani 2017): choose among fitting tiles by WHAT THEY COMPUTE on probe inputs,
no word or code features. Train a softmax over behaviour groups on self-made tasks (ct_labeled), test offline on the
MBPP dev oracle dump (or11, labels from hidden tests). Run inside bubblewrap.
Usage: behav_choice.py feats  → writes /mnt/data/kham/sbx/behav_feats.json ; behav_choice.py fit → results"""
import resource; resource.setrlimit(resource.RLIMIT_AS, (3_000_000_000, 3_000_000_000))
import ast, copy, json, math, random, re, signal, sys, collections, functools, itertools, string, operator, heapq, bisect
G = dict(math=math, collections=collections, functools=functools, itertools=itertools, re=re, string=string,
         operator=operator, heapq=heapq, bisect=bisect)
class TO(BaseException):
    pass
def _h(*_):
    raise TO()
signal.signal(signal.SIGALRM, _h)


def mut(v, r):
    if isinstance(v, bool):
        return not v if r.random() < .5 else v
    if isinstance(v, int):
        return v + r.choice([-3, -2, -1, 1, 2, 3, 7, -7]) if r.random() < .8 else r.randint(-20, 50)
    if isinstance(v, float):
        return round(v * r.choice([.5, 1.5, 2, -1]) + r.random(), 3)
    if isinstance(v, str):
        s = list(v); op = r.randrange(4)
        if op == 0 and s: r.shuffle(s)
        elif op == 1 and s: s = s[:r.randrange(len(s))]
        elif op == 2: s += r.sample(list(v or "ab"), min(2, len(v or "ab")))
        else: s = [c.upper() if r.random() < .3 else c for c in s]
        return "".join(s)
    if isinstance(v, (list, tuple)):
        s = [mut(x, r) if r.random() < .3 else x for x in v]; op = r.randrange(3)
        if op == 0: r.shuffle(s)
        elif op == 1 and s: s = s[:-1]
        elif s: s.append(copy.deepcopy(r.choice(s)))
        return type(v)(s) if isinstance(v, tuple) else s
    if isinstance(v, dict):
        return dict(v)
    return v


def call(f, a):
    signal.setitimer(signal.ITIMER_REAL, 0.2)
    try:
        return ("ok", f(*copy.deepcopy(a)))
    except BaseException:
        return ("err", None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def key(v):
    try:
        return repr(v)[:200]
    except Exception:
        return "?"


def feats(code, ex, probes, single):
    ns = dict(G)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.5); exec(code, ns); signal.setitimer(signal.ITIMER_REAL, 0); f = ns["_tile"]
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0); return None, None
    outs = [call(f, a) for a in probes]
    ok = [o for s, o in outs if s == "ok"]; n = len(probes)
    want_t = {type(o) for _, o in ex}
    sig = "|".join(key(o) if s == "ok" else "E" for s, o in outs)
    keys = [key(o) for o in ok]
    def rel(test):
        c = 0
        for (s, o), a in zip(outs, probes):
            if s == "ok":
                try: c += bool(test(o, a))
                except Exception: pass
        return c / max(1, len(ok))
    seqs = lambda a: [x for x in a if isinstance(x, (list, tuple, str))]
    # argument sensitivity: mutate one argument at a time on the first example
    sens = []
    base = call(f, ex[0][0])
    for k in range(len(ex[0][0])):
        ch = 0
        for a in single[k]:
            ch += key(call(f, a)[1]) != key(base[1])
        sens.append(ch / max(1, len(single[k])))
    x = dict(crash=1 - len(ok) / n, const=float(len(set(keys)) <= 1), distinct=len(set(keys)) / max(1, len(keys)),
             tchange=sum(type(o) not in want_t for o in ok) / max(1, len(ok)),
             eq_input=rel(lambda o, a: any(key(o) == key(x) for x in a)),
             len_eq=rel(lambda o, a: any(len(o) == len(x) for x in seqs(a))),
             subset=rel(lambda o, a: any(set(o) <= set(x) for x in seqs(a)) if isinstance(o, (list, tuple, str)) else False),
             perm=rel(lambda o, a: any(sorted(map(key, o)) == sorted(map(key, x)) for x in seqs(a)) if isinstance(o, (list, tuple, str)) else False),
             none_rate=sum(o is None or o == [] or o == "" for o in ok) / max(1, len(ok)),
             ignores_arg=float(any(s == 0 for s in sens)) if sens else 0.0, min_sens=min(sens) if sens else 1.0,
             codelen=math.log1p(len(code)) / 6)
    return x, sig


def task_feats(tid, ex, fits):
    r = random.Random(hash(tid) % 1000)
    probes = [a for a, _ in ex] + [tuple(mut(v, r) for v in ex[i % len(ex)][0]) for i in range(16)]
    single = [[tuple(mut(v, r) if j == k else v for j, v in enumerate(ex[0][0])) for _ in range(4)] for k in range(len(ex[0][0]))]
    groups = {}
    for i, (code, y) in enumerate(fits):
        x, sig = feats(code, ex, probes, single)
        if x is None:
            continue
        g = groups.setdefault(sig, {"x": x, "y": False, "n": 0, "first": i})
        g["y"] = g["y"] or bool(y); g["n"] += 1
    out = []
    for g in groups.values():
        g["x"]["agree"] = math.log1p(g["n"]); g["x"]["first"] = float(g["first"] == min(h["first"] for h in groups.values()))
        out.append(g)
    return out


def load_ct():
    tasks = {json.loads(l)["task_id"]: json.loads(l) for l in open("/mnt/data/kham/m2/choicetrain.jsonl")}
    for l in open("/mnt/data/kham/m2/ct_labeled.jsonl"):
        r = json.loads(l); t = tasks.get(r["task_id"])
        if not t or not r["fits"]:
            continue
        ex = [(tuple(a), o) for a, o in t["examples"][:3]]
        yield r["task_id"], ex, [(f["code"], f.get("y")) for f in sorted(r["fits"], key=lambda f: f["i"])]


def load_mbpp():
    labels = json.load(open("/mnt/data/kham/m2/or11_mbpp_oracle.jsonl.labels.json"))
    by = collections.OrderedDict()
    for l, y in zip(open("/mnt/data/kham/m2/or11_mbpp_oracle.jsonl"), labels):
        r = json.loads(l); by.setdefault(r["task_id"], []).append((r["solution"], y))
    for tid, sols in by.items():
        m = re.search(r"assert\s+(.+?)\s*==\s*(.+)\n", sols[0][0])
        try:
            call_ = ast.parse(m.group(1), mode="eval").body
            args = tuple(ast.literal_eval(a) for a in call_.args); out = ast.literal_eval(m.group(2))
        except Exception:
            continue
        fits = []
        for s, y in sols:
            i = s.find("def _tile("); j = s.find("\ndef ", i + 5)
            if i >= 0 and j > i:
                fits.append((s[i:j], y))
        if fits:
            yield tid, [(args, out)], fits


if sys.argv[1] == "feats":
    data = {"ct": [], "mbpp": []}
    for name, src in (("ct", load_ct()), ("mbpp", load_mbpp())):
        for n, (tid, ex, fits) in enumerate(src):
            gs = task_feats(tid, ex, fits[:40])
            if gs:
                data[name].append({"task_id": tid, "groups": [{"x": g["x"], "y": g["y"]} for g in gs]})
            if n % 100 == 0:
                print(name, n, flush=True)
    json.dump(data, open("/mnt/data/kham/sbx/behav_feats.json", "w"))
    print({k: len(v) for k, v in data.items()})
