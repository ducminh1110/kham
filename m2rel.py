"""R-0166 (agent 6 experiment A): switch the chosen answer only when the task text decides a real disagreement.

A table links description phrases to RELATIONS between two outputs on the same input (longer, sorted, boundary
kept, duplicates removed, off by one, case changed, ...). It is learned on teacher minimal pairs only (m2pairs.py
output: an exercise's own solution vs a one-site mutant that fails the exercise's asserts); never on benchmark or
screen tasks. A relation-only bias is learned too and dropped at use time, so a relation can only win through text.

  build  PAIRS... OUT   run orig and mutant on the exercise's assert inputs, keep the first input where they
                        differ, write {desc, feats(orig vs mut)}   (run inside bwrap: executes generated code)
  train  DATA OUT       logistic regression on (phrase x relation) + relation bias; tau at 90% precision on 10%
  apps   MODEL DUMP RES TASKS PER [--shuffle]   offline switch test on chooser-visible fits (run inside bwrap)
"""
import ast, collections, copy, hashlib, json, math, os, random, re, signal, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- relations between two output values

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _seq(v):
    return isinstance(v, (list, tuple))

def _hashable_counter(v):
    try:
        return collections.Counter(repr(e) for e in v)
    except Exception:
        return None

def rel_feats(a, b, args):
    """Directional relations of output a against output b on the same input args."""
    f = []
    if a is None and b is not None:
        f.append("a_none")
    if b is None and a is not None:
        f.append("b_none")
    if isinstance(a, bool) and isinstance(b, bool):
        f.append("a_true" if a else "a_false")
        return f
    if _num(a) and _num(b):
        f.append("num_gt" if a > b else "num_lt")
        if abs(a - b) == 1:
            f.append("off1_gt" if a > b else "off1_lt")
        if a == 0 or b == 0:
            f.append("a_zero" if a == 0 else "b_zero")
        if (a < 0) != (b < 0):
            f.append("a_neg" if a < 0 else "b_neg")
        if b != 0 and a == -b:
            f.append("negated")
        if isinstance(a, float) != isinstance(b, float):
            f.append("a_float" if isinstance(a, float) else "b_float")
        if b and a and abs(a) > abs(b) and a % b == 0 if isinstance(a, int) and isinstance(b, int) and b else False:
            f.append("a_multiple")
        return f
    if isinstance(a, str) and isinstance(b, str):
        if len(a) != len(b):
            f.append("len_gt" if len(a) > len(b) else "len_lt")
        if a.lower() == b.lower():
            f.append("case_only")
            f.append("a_more_lower" if sum(c.islower() for c in a) > sum(c.islower() for c in b) else "a_more_upper")
        if a.strip() == b.strip() or a.replace(" ", "") == b.replace(" ", ""):
            f.append("space_only")
        if a == b[::-1]:
            f.append("reversed")
        if sorted(a) == sorted(b) and a != b:
            f.append("same_chars_other_order")
        if b and b in a and a != b:
            f.append("a_contains_b")
        if a and a in b and a != b:
            f.append("b_contains_a")
        if a == "" or b == "":
            f.append("a_empty" if a == "" else "b_empty")
        return f
    if _seq(a) and _seq(b):
        if type(a) != type(b):
            f.append("a_tuple" if isinstance(a, tuple) else "a_list")
        if len(a) != len(b):
            f.append("len_gt" if len(a) > len(b) else "len_lt")
            if abs(len(a) - len(b)) == 1:
                f.append("len_off1_gt" if len(a) > len(b) else "len_off1_lt")
        ca, cb = _hashable_counter(a), _hashable_counter(b)
        if ca is not None and cb is not None:
            if ca == cb and list(a) != list(b):
                f.append("same_items_other_order")
                if list(a) == list(b)[::-1]:
                    f.append("reversed")
            elif not (ca - cb) and (cb - ca):
                f.append("a_subset")
            elif not (cb - ca) and (ca - cb):
                f.append("a_superset")
            da, db = len(ca) < len(a), len(cb) < len(b)
            if da != db:
                f.append("a_has_dups" if da else "b_has_dups")
        try:
            sa, sb = list(a) == sorted(a), list(b) == sorted(b)
            if sa != sb:
                f.append("a_sorted" if sa else "b_sorted")
            ra, rb = list(a) == sorted(a, reverse=True), list(b) == sorted(b, reverse=True)
            if ra != rb and len(a) > 1 and len(b) > 1:
                f.append("a_desc" if ra else "b_desc")
        except Exception:
            pass
        if len(a) == 0 or len(b) == 0:
            f.append("a_empty" if len(a) == 0 else "b_empty")
        # boundary: an integer argument n appears in one output and not in the other
        for x in args:
            if isinstance(x, int) and not isinstance(x, bool):
                ia, ib = x in a, x in b
                if ia != ib:
                    f.append("a_has_arg" if ia else "b_has_arg")
        for x in args:
            if _seq(x) and x:
                try:
                    if (x[0] in a) != (x[0] in b):
                        f.append("a_has_first" if x[0] in a else "b_has_first")
                    if (x[-1] in a) != (x[-1] in b):
                        f.append("a_has_last" if x[-1] in a else "b_has_last")
                except Exception:
                    pass
        return f
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            f.append("len_gt" if len(a) > len(b) else "len_lt")
        return f
    ta, tb = type(a).__name__, type(b).__name__
    if ta != tb:
        f.append("type_" + ta + "_vs_" + tb)
    return f

FLIP = {}
for x, y in [("a_none", "b_none"), ("a_true", "a_false"), ("num_gt", "num_lt"), ("off1_gt", "off1_lt"),
             ("a_zero", "b_zero"), ("a_neg", "b_neg"), ("a_float", "b_float"), ("len_gt", "len_lt"),
             ("a_more_lower", "a_more_upper"), ("a_contains_b", "b_contains_a"), ("a_empty", "b_empty"),
             ("a_tuple", "a_list"), ("len_off1_gt", "len_off1_lt"), ("a_subset", "a_superset"),
             ("a_has_dups", "b_has_dups"), ("a_sorted", "b_sorted"), ("a_desc", "b_desc"),
             ("a_has_arg", "b_has_arg"), ("a_has_first", "b_has_first"), ("a_has_last", "b_has_last")]:
    FLIP[x] = y; FLIP[y] = x

def flip(feats):
    out = []
    for r in feats:
        if r.startswith("type_"):
            p = r[5:].split("_vs_"); out.append("type_" + p[1] + "_vs_" + p[0])
        else:
            out.append(FLIP.get(r, r))
    return out

# ---------------------------------------------------------------- text phrases

STOP = set("the a an of to and in is that for with be it as by on this are from at or its which".split())

def phrases(text):
    w = re.findall(r"[a-z]+|\d+|[<>=!]=?", text.lower())[:200]
    out = set(x for x in w if x not in STOP)
    out |= {a + "_" + b for a, b in zip(w, w[1:])}
    return out

# ---------------------------------------------------------------- sandboxed execution helpers

def _lit(s):
    try:
        return ast.literal_eval(s)
    except Exception:
        return None

def call_args(test, name):
    """Literal arguments of the first call to name in an assert line."""
    try:
        t = ast.parse(test)
    except SyntaxError:
        return None
    for n in ast.walk(t):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name and not n.keywords:
            try:
                return [ast.literal_eval(a) for a in n.args]
            except Exception:
                return None
    return None

def run_child(fn, wall=3.0):
    r, w = os.pipe(); pid = os.fork()
    if pid == 0:
        os.close(r); os.setsid()
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30)); signal.alarm(int(wall) + 2)
        try:
            out = json.dumps(fn())
        except BaseException:
            out = "null"
        os.write(w, out.encode()); os._exit(0)
    os.close(w); buf = b""
    import select, time
    end = time.time() + wall + 1
    while True:
        left = end - time.time()
        if left <= 0:
            break
        rd, _, _ = select.select([r], [], [], left)
        if not rd:
            break
        chunk = os.read(r, 1 << 16)
        if not chunk:
            break
        buf += chunk
    os.close(r)
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        pass
    os.waitpid(pid, 0)
    try:
        return json.loads(buf.decode() or "null")
    except Exception:
        return None

def _outs(src, name, argsets):
    res = []
    g = {}
    exec(src, g)
    f = g[name]
    def _al(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, _al)
    for a in argsets:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        try:
            res.append(repr(f(*copy.deepcopy(a)))[:400])
        except BaseException:
            res.append("ERR")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    return res

# ---------------------------------------------------------------- build

def build(pair_files, out, n_max=60000, seed=0, part=0, parts=1):
    tests = {}
    rows = []
    for pf in pair_files:
        for l in open(pf):
            rows.append(l)
    random.Random(seed).shuffle(rows)
    w = open(out, "w"); kept = seen = 0
    for l in rows:
        if kept >= n_max:
            break
        p = json.loads(l)
        if int(hashlib.md5(p["file"].encode()).hexdigest()[:6], 16) % parts != part:
            continue
        seen += 1
        root = p["root"]
        if root not in tests:
            tests[root] = {}
            tp = os.path.join(root, "_tests.jsonl")
            if os.path.exists(tp):
                for tl in open(tp):
                    try:
                        t = json.loads(tl); tests[root][t["file"]] = t["tests"]
                    except Exception:
                        pass
        ts = tests[root].get(p["file"])
        if not ts:
            continue
        argsets = [a for a in (call_args(t, p["name"]) for t in ts) if a is not None]
        if not argsets:
            continue
        o = run_child(lambda: _outs(p["orig"], p["name"], argsets))
        m = run_child(lambda: _outs(p["mut"], p["name"], argsets))
        if not o or not m:
            continue
        for a, x, y in zip(argsets, o, m):
            if x != y and x != "ERR" and y != "ERR":
                vx, vy = _lit(x), _lit(y)
                if vx is None and x != "None" or vy is None and y != "None":
                    continue
                fe = rel_feats(vx, vy, a)
                if fe:
                    w.write(json.dumps({"desc": p["desc"], "change": p["change"], "f": fe, "file": p["file"]}) + "\n")
                    kept += 1
                break
        if seen % 2000 == 0:
            print(json.dumps({"seen": seen, "kept": kept}), flush=True)
    w.close()
    print(json.dumps({"seen": seen, "kept": kept}), flush=True)

# ---------------------------------------------------------------- model

def H(s, D=1 << 22):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % D

class Model:
    def __init__(self, w=None, bias=None):
        self.w = w or {}; self.bias = bias or {}

    def text_score(self, ph, feats):
        return sum(self.w.get(p + "|" + r, 0.0) for r in feats for p in ph)

    def full(self, ph, feats):
        return self.text_score(ph, feats) + sum(self.bias.get(r, 0.0) for r in feats)

def train(data, out, epochs=4, lr=0.1, l2=1e-5):
    rows = [json.loads(l) for l in open(data)]
    fam = lambda r: int(hashlib.md5(r["file"].encode()).hexdigest()[:2], 16) % 10
    tr = [r for r in rows if fam(r) != 0]; te = [r for r in rows if fam(r) == 0]
    M = Model(); rnd = random.Random(1)
    for ep in range(epochs):
        rnd.shuffle(tr)
        for r in tr:
            ph = phrases(r["desc"])
            for feats, y in ((r["f"], 1.0), (flip(r["f"]), 0.0)):
                z = M.full(ph, feats); z = max(-30, min(30, z)); p = 1 / (1 + math.exp(-z)); g = p - y
                for f in feats:
                    M.bias[f] = M.bias.get(f, 0.0) - lr * g
                    for q in ph:
                        k = q + "|" + f
                        M.w[k] = M.w.get(k, 0.0) * (1 - lr * l2) - lr * g
        print(json.dumps({"epoch": ep, "w": len(M.w)}), flush=True)
    # held-out: text margin of the right side over the wrong side, relation bias dropped
    margins = []
    for r in te:
        ph = phrases(r["desc"])
        margins.append(M.text_score(ph, r["f"]) - M.text_score(ph, flip(r["f"])))
    acc = sum(m > 0 for m in margins) / max(1, len(margins))
    # tau: smallest margin threshold with >= 90% precision among |m| > tau decisions
    tau = None
    for t in sorted(set(round(abs(m), 3) for m in margins)):
        dec = [m for m in margins if abs(m) > t]
        if len(dec) < 50:
            break
        if sum(m > 0 for m in dec) / len(dec) >= 0.9:
            tau = t; break
    cov = sum(abs(m) > (tau if tau is not None else 1e9) for m in margins) / max(1, len(margins))
    bias_only = sum((sum(M.bias.get(f, 0) for f in r["f"]) - sum(M.bias.get(f, 0) for f in flip(r["f"]))) > 0
                    for r in te) / max(1, len(te))
    w = {k: round(v, 4) for k, v in M.w.items() if abs(v) > 0.02}
    json.dump({"w": w, "bias": M.bias, "tau": tau}, open(out, "w"))
    print(json.dumps({"train": len(tr), "heldout": len(te), "text_acc": round(acc, 3), "bias_only_acc":
                      round(bias_only, 3), "tau": tau, "coverage_at_tau": round(cov, 3), "kept_w": len(w)}))

# ---------------------------------------------------------------- offline APPS switch test

def _body(s):
    i = s.find("\nimport math")
    return s[i + 1:] if i >= 0 else s

def _tile_outs(src, argsets):
    return _outs(src, "_tile", argsets)

def apps(model, dump, res, tasks, per, shuffle=False, out=None):
    import m2probe
    M = json.load(open(model)); Mo = Model(M["w"], M["bias"]); tau = M["tau"] or 0.0
    T = {json.loads(l)["task_id"]: json.loads(l) for l in open(tasks)}
    R = json.load(open(res)); P = json.load(open(per))
    by = collections.defaultdict(list)
    for i, l in enumerate(open(dump)):
        x = json.loads(l); by[x["task_id"]].append((x["solution"], R[f"{x['task_id']}#{i}"]))
    texts = {t: " ".join(T[t]["words"]) for t in by}
    if shuffle:
        keys = sorted(by); kinds = collections.defaultdict(list)
        for t in keys:
            kinds[tuple(T[t]["kinds"])].append(t)
        rnd = random.Random(7); new = {}
        for k, ts in kinds.items():
            perm = ts[:]; rnd.shuffle(perm)
            if len(ts) > 1:
                while any(a == b for a, b in zip(ts, perm)):
                    rnd.shuffle(perm)
            for a, b in zip(ts, perm):
                new[a] = texts[b]
        texts = new
    gain = loss = switched = 0; rows = []
    for t, sols in by.items():
        ex = [(e[0], e[1]) for e in T[t]["examples"]]
        prs = m2probe.probes(ex, cap=30)
        if not prs:
            continue
        argsets = [a for a, _ in prs]
        default_ok = bool(P.get(t))
        # default = the dumped sample equal to the default answer: first sample (hybrid order) is not guaranteed;
        # caller passes per-task default index via the 'def' map built in main()
        di = DEF.get(t)
        if di is None:
            continue
        outs = [run_child(lambda s=s: _tile_outs(_body(s), argsets), wall=8) for s, _ in sols]
        if outs[di] is None:
            continue
        groups = collections.OrderedDict()
        for i, o in enumerate(outs):
            if o is None:
                continue
            groups.setdefault(tuple(o), []).append(i)
        ph = phrases(texts[t])
        dsig = tuple(outs[di]); winners = []
        for sig, idx in groups.items():
            if sig == dsig:
                continue
            margin = 0.0; n = 0
            for a, x, y in zip(argsets, sig, dsig):
                if x != y and x != "ERR" and y != "ERR":
                    vx, vy = _lit(x), _lit(y)
                    if (vx is None and x != "None") or (vy is None and y != "None"):
                        continue
                    fe = rel_feats(vx, vy, a)
                    if fe:
                        margin += Mo.text_score(ph, fe) - Mo.text_score(ph, flip(fe)); n += 1
            if n and margin / n > tau:
                winners.append((margin / n, idx))
        if len(winners) == 1:
            k = winners[0][1][0]; switched += 1
            new_ok = sols[k][1]
            if new_ok and not default_ok:
                gain += 1
            if default_ok and not new_ok:
                loss += 1
            rows.append({"task": t, "default_ok": default_ok, "new_ok": new_ok, "margin": round(winners[0][0], 3)})
    res_ = {"tasks": len(by), "switched": switched, "gain": gain, "loss": loss, "net": gain - loss, "tau": tau,
            "shuffle": shuffle}
    print(json.dumps(res_))
    if out:
        json.dump({"summary": res_, "rows": rows}, open(out, "w"), indent=1)

DEF = {}

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        part, parts = (int(x) for x in os.environ.get("REL_PART", "0/1").split("/"))
        build(sys.argv[2:-1], sys.argv[-1], n_max=int(os.environ.get("REL_N", "60000")), part=part, parts=parts)
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3])
    elif cmd == "apps":
        a = sys.argv[2:]
        shuffle = "--shuffle" in a; a = [x for x in a if x != "--shuffle"]
        model, dump, res, tasks, per, deff = a[:6]
        DEF.update(json.load(open(deff)))
        apps(model, dump, res, tasks, per, shuffle, a[6] if len(a) > 6 else None)
