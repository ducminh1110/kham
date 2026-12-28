"""KHAM-S1 (owner: "make it think up solutions"): synthesis of accumulator loops, the program shape that most
missing solutions have (55% contain a loop, research/reasoning-2026-12-27.md §1) and that expression search cannot
reach. Searches programs of the form

    acc = INIT
    for x in SEQ:                 (or: for i, x in enumerate(SEQ); for i in range(N))
        if COND: acc = STEP       (COND optional)
    return POST(acc)

STEP and COND are small expressions over {acc, x, i, parameters, constants} built bottom-up; candidate step
functions are pruned by observational equivalence on (acc, x) samples (LambdaBeam's idea: a lambda is its behaviour).
Every candidate program is run on the task's examples; the first ones that reproduce all outputs are returned.
Generic Python only, no task knowledge."""
import itertools, signal, time

UNOPS = ["{}", "len({})", "abs({})", "-{}", "{} * {}", "str({})", "int({})", "{}.lower()", "{}.upper()", "{}[::-1]",
         "{}[0]", "{}[-1]", "{} % 2", "{} // 2"]
BINOPS = ["{} + {}", "{} - {}", "{} * {}", "max({}, {})", "min({}, {})", "{} // {}", "{} % {}", "{} == {}",
          "{} < {}", "{} > {}", "{} and {}", "{} or {}", "{} + [{}]", "{} + ({},)", "[{}] + {}", "{} | {{{}}}"]
PREDS = ["{} > 0", "{} < 0", "{} % 2 == 0", "{} % 2 == 1", "{} != 0", "{}.isdigit()", "{}.isalpha()", "{}.isupper()",
         "{}.islower()", "{} in 'aeiouAEIOU'", "{} not in {}", "{} in {}", "{} > {}", "{} < {}", "{} == {}",
         "{} != {}", "{} >= {}", "{} <= {}", "{} % {} == 0", "len({}) > {}"]
POST = ["{}", "len({})", "sorted({})", "{}[::-1]", "''.join({})", "list({})", "sum({})", "bool({})", "not {}",
        "max({})", "min({})", "len(set({}))", "sorted(set({}))", "tuple({})"]


class _TO(BaseException):
    pass


def _al(*_):
    raise _TO()


def _safe_eval(code, env, t=0.02):
    signal.setitimer(signal.ITIMER_REAL, t)
    try:
        return True, eval(code, env)
    except BaseException:
        return False, None
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); break
            except _TO:
                continue


def fold_search(params, ex, budget, G, consts=("0", "1", "2")):
    """Returns a list of matching program bodies (as `def _tile(...)` source)."""
    old = signal.signal(signal.SIGALRM, _al)
    t_end = time.time() + budget
    try:
        return _run(params, ex, t_end, G, consts)
    except _TO:
        return []
    finally:
        while True:                      # a pending alarm may fire during cleanup; retry until it is off
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old); break
            except _TO:
                continue


def _run(params, ex, t_end, G, consts):
    envs = [dict(zip(params, [__import__("copy").deepcopy(v) for v in a])) for a, _ in ex]
    target = [o for _, o in ex]
    out = []
    seqs, ints = [], []
    for p in params:
        vs = [e[p] for e in envs]
        if all(isinstance(v, (list, tuple, str)) for v in vs):
            seqs.append((f"{p}", "x")); seqs.append((f"enumerate({p})", "ix"))
        if all(isinstance(v, int) and not isinstance(v, bool) for v in vs):
            ints.append(p); seqs.append((f"range({p})", "x")); seqs.append((f"range(1, {p} + 1)", "x"))
            seqs.append((f"str({p})", "x"))
    if not seqs:
        return out
    others = list(params)
    inits = ["0", "1", "[]", "''", "True", "False", "None", "()", "set()", "{}"] + others
    atoms = ["acc", "x", "i"] + others + list(consts)
    # step expressions: atoms, unary of atoms, binary of (atom, atom) and (unary, atom)
    lvl1 = list(atoms) + [u.format(a, a) if u.count("{}") == 2 else u.format(a) for u in UNOPS[1:] for a in atoms]
    steps = list(lvl1) + [b.format(a, c) for b in BINOPS for a in lvl1[:60] for c in atoms]
    import re as _re
    steps = [s for s in steps if _re.search(r"\bacc\b", s) and _re.search(r"\b(x|i)\b", s)]   # a real accumulator
    steps = sorted(dict.fromkeys(steps), key=len)
    conds = [None] + [p.format(a, c) for p in PREDS for a in ("x", "i") for c in (["acc"] + others + list(consts))]
    conds = list(dict.fromkeys(conds))
    # observational equivalence of step expressions on sampled (acc, x, i) triples taken from the examples
    samples = []
    for e in envs:
        for p in params:
            v = e[p]
            if isinstance(v, (list, tuple, str)) and v:
                for k, x in enumerate(list(v)[:4]):
                    for acc in (0, 1, [], "", list(v)[:k], x):
                        samples.append(dict(e, acc=acc, x=x, i=k))
            if isinstance(v, int) and not isinstance(v, bool):
                for k in range(min(abs(v), 3) + 1):
                    for acc in (0, 1, [], ""):
                        samples.append(dict(e, acc=acc, x=k, i=k))
    samples = samples[:24]
    seen, uniq = set(), []
    for s in steps:
        if time.time() > t_end:
            break
        try:
            code = compile(s, "<s>", "eval")
        except SyntaxError:
            continue
        sig = []
        for env in samples:
            ok, v = _safe_eval(code, dict(G, **env))
            sig.append(repr(v)[:60] if ok else "!")
        sig = tuple(sig)
        if sig not in seen and any(x != "!" for x in sig):
            seen.add(sig); uniq.append(s)
    import copy as _cp
    cands = [(len(init) + len(st) + len(seq) / 4, None, seq, kind, init, st)
             for (seq, kind) in seqs for init in inits for st in uniq[:300]]
    cands += [(len(init) + len(st) + len(seq) / 4 + len(cond) + 5, cond, seq, kind, init, st)
              for cond in conds if cond for (seq, kind) in seqs for init in inits for st in uniq[:30]]
    cands.sort(key=lambda c: c[0])
    for _, cond, seq, kind, init, st in cands:
        if time.time() > t_end or len(out) >= 4:
            break
        head = "for i, x in " + seq if kind == "ix" else "for x in " + seq
        body = f"    acc = {init}\n    i = 0\n    {head}:\n" + \
               (f"        if {cond}:\n            acc = {st}\n" if cond else f"        acc = {st}\n") + \
               ("" if kind == "ix" else "        i += 1\n")
        ns = dict(G)
        try:
            exec("def _f(" + ", ".join(params) + "):\n" + body + "    return acc\n", ns)
        except BaseException:
            continue
        f = ns["_f"]; res = []
        for env in envs:
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            try:
                res.append(f(*[_cp.deepcopy(env[p]) for p in params]))
            except BaseException:
                res = None
            finally:
                while True:
                    try:
                        signal.setitimer(signal.ITIMER_REAL, 0); break
                    except _TO:
                        continue
            if res is None:
                break
        if res is None:
            continue
        for post in POST:
            okall = True
            for v, want in zip(res, target):
                ok, w = _safe_eval(post.format("_v"), dict(G, _v=v))
                if not ok or w != want or type(w) != type(want):
                    okall = False; break
            if okall:
                out.append("def _tile(" + ", ".join(params) + "):\n" + body + f"    return {post.format('acc')}\n")
                break
    return _rank(out)


# ---- KHAM-S1b: three more program shapes, built from the same behaviour-pruned pieces -------------------------
SHAPES = {
    # early exit: any / all / first match
    "exit": "    for {loop}:\n        if {cond}:\n            return {hit}\n    return {miss}\n",
    # pairs / substrings: count or collect over i < j
    "pair": "    acc = {init}\n    for i in range(len({s})):\n        for j in range(i + 1, len({s}) + {e}):\n"
            "            if {cond}:\n                acc = {step}\n    return {post}\n",
    # digits of an integer
    "digit": "    acc = {init}\n    m = abs({n})\n    while m:\n        x = m % 10\n        acc = {step}\n        m //= 10\n"
             "    return {post}\n",
}


def shapes_search(params, ex, budget, G, consts=("0", "1", "2")):
    old = signal.signal(signal.SIGALRM, _al)
    t_end = time.time() + budget
    try:
        return _shapes(params, ex, t_end, G, list(consts))
    except _TO:
        return []
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old); break
            except _TO:
                continue


def _check(src, params, ex, G):
    import copy as _cp
    ns = dict(G)
    try:
        exec(src, ns)
    except BaseException:
        return False
    f = ns["_tile"]
    for a, want in ex:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        try:
            got = f(*[_cp.deepcopy(v) for v in a])
        except BaseException:
            return False
        finally:
            while True:
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0); break
                except _TO:
                    continue
        if got != want or type(got) != type(want):
            return False
    return True


def _shapes(params, ex, t_end, G, consts):
    out = []
    head = "def _tile(" + ", ".join(params) + "):\n"
    first = [a for a, _ in ex]
    seqp = [p for k, p in enumerate(params) if all(isinstance(a[k], (list, tuple, str)) for a in first)]
    intp = [p for k, p in enumerate(params) if all(isinstance(a[k], int) and not isinstance(a[k], bool) for a in first)]
    outs = [o for _, o in ex]
    boolout = all(isinstance(o, bool) for o in outs)
    others = [p for p in params]
    cands = []
    # exit shape (bool or first-element outputs)
    for s in seqp:
        for loop in (f"x in {s}", f"i, x in enumerate({s})", f"i in range(len({s}) - 1)"):
            xs = ["x"] if "x" in loop.split(" in ")[0] else [f"{s}[i]", f"{s}[i + 1]"]
            conds = []
            for a in xs:
                conds += [p.format(a, c) for p in ("{} > {}", "{} < {}", "{} == {}", "{} % {} == 0", "{} in {}", "{} not in {}")
                          for c in others + consts if c != s]
                conds += [f"{a} % 2 == 0", f"{a} % 2 == 1", f"{a} < 0", f"{a}.isdigit()", f"{a}.isupper()"]
            if len(xs) == 2:
                conds += [f"{xs[0]} > {xs[1]}", f"{xs[0]} < {xs[1]}", f"{xs[0]} == {xs[1]}", f"{xs[0]} >= {xs[1]}",
                          f"{xs[0]} <= {xs[1]}", f"{xs[1]} - {xs[0]} != 1", f"abs({xs[1]} - {xs[0]}) != 1"]
            hits = [("True", "False"), ("False", "True")] if boolout else [("x", "None"), ("i", "-1"), ("x", "-1")]
            for c in conds:
                for h, m in hits:
                    cands.append((len(c), SHAPES["exit"].format(loop=loop, cond=c, hit=h, miss=m)))
    # pair shape
    for s in seqp:
        for e in ("0", "1"):
            sub = f"{s}[i:j]"
            conds = [f"{s}[i] == {s}[j]", f"{s}[i] + {s}[j] == {o}" if (o := next((p for p in intp), None)) else None,
                     f"{s}[i] > {s}[j]", f"{s}[i] < {s}[j]", f"{s}[i] != {s}[j]",
                     f"{sub} == {sub}[::-1]", f"len(set({sub})) == len({sub})",
                     f"{sub}[0] == {sub}[-1]", "True"]
            if e == "0":
                conds = [c for c in conds if c and f"{s}[j]" in c]
            else:
                conds = [c for c in conds if c and f"{s}[j]" not in c]
            for c in conds:
                for init, step, post in (("0", "acc + 1", "acc"), ("[]", f"acc + [({s}[i], {s}[j])]", "acc"),
                                         ("[]", f"acc + [{sub}]", "acc"), ("0", f"max(acc, j - i)", "acc")):
                    cands.append((len(c) + len(step), SHAPES["pair"].format(s=s, e=e, cond=c, init=init, step=step, post=post)))
    # digit shape
    for n in intp:
        for init, step in (("0", "acc + x"), ("0", "acc + 1"), ("1", "acc * x"), ("0", "acc * 10 + x"), ("[]", "[x] + acc"),
                           ("0", "acc + x * x"), ("0", "max(acc, x)"), ("9", "min(acc, x)"), ("0", "acc + (x % 2 == 0)"),
                           ("0", "acc + (x % 2 == 1)"), ("''", "str(x) + acc")):
            for post in ("acc", f"acc == {n}", "acc % 2 == 0", "len(acc)", "sorted(acc)", f"{n} % acc == 0 if acc else False",
                         f"acc ** 2 == {n}", "int(acc)" if init == "''" else "acc"):
                cands.append((len(step) + len(post), SHAPES["digit"].format(n=n, init=init, step=step, post=post)))
    seen = set()
    for _, body in sorted(cands, key=lambda c: c[0]):
        if time.time() > t_end or len(out) >= 40:
            break
        if body in seen:
            continue
        seen.add(body)
        src = head + body
        if _check(src, params, ex, G):
            out.append(src)
    return _rank(out)


PRIOR = [None]          # KHAM-F1: optional f(src) -> relevance of a program to the task text (higher first)


def _rank(fits):
    if PRIOR[0] is None:
        return sorted(fits, key=_occam)
    return sorted(fits, key=lambda s: (_occam(s)[0], -round(PRIOR[0](s), 2), _occam(s)[1]))


def _occam(src):
    """Generalisation prior: programs that relate the inputs to each other beat programs that lean on literal
    constants (a constant that happens to separate 2-3 examples is the usual chance fit)."""
    import re as _re
    body = src.split("\n", 1)[1]
    body = _re.sub(r"range\(i \+ 1, len\(\w+\) \+ [01]\)|len\(\w+\) - 1|i \+ 1|m //= 10|m % 10|% 2", "", body)
    lits = len(_re.findall(r"(?<![\w.\[])\d+(?![\w.])", body))
    return (lits, len(body))


# ---- KHAM-S1c: comprehension shape, and sub-goal splitting for tuple outputs ------------------------------------
def comp_search(params, ex, budget, G, consts=("0", "1", "2")):
    old = signal.signal(signal.SIGALRM, _al)
    t_end = time.time() + budget
    try:
        head = "def _tile(" + ", ".join(params) + "):\n"
        first = [a for a, _ in ex]
        seqp = [p for k, p in enumerate(params) if all(isinstance(a[k], (list, tuple, str)) for a in first)]
        intp = [p for k, p in enumerate(params) if all(isinstance(a[k], int) and not isinstance(a[k], bool) for a in first)]
        others = list(params) + list(consts)
        cands = []
        srcs = [(f"i, x in enumerate({s})", s) for s in seqp] + [(f"x in range({n})", n) for n in intp] + \
               [(f"x in range(1, {n} + 1)", n) for n in intp] + [(f"x in str({n})", n) for n in intp]
        exprs = ["x", "i", "x * x", "i * x", "x * i", "-x", "abs(x)", "x + 1", "x - 1", "int(x)", "str(x)", "x.upper()",
                 "x.lower()", "x[::-1]", "len(x)", "x * 2", "x // 2", "x % 2", "(i, x)", "x ** 3"] + \
                [f"x {op} {c}" for op in ("+", "-", "*", "%", "//") for c in others if c not in ("0",)]
        conds = [None, "x > 0", "x < 0", "x % 2 == 0", "x % 2 == 1", "i % 2 == 0", "i % 2 == 1", "i % 3 == 0",
                 "x != 0", "x", "not x", "x.isdigit()", "x.isalpha()", "x.isupper()", "x.islower()", "x in 'aeiouAEIOU'",
                 "int(x) % 2 == 1", "int(x) % 2 == 0", "i > 0"] + \
                [f"x {op} {c}" for op in (">", "<", "==", "!=", ">=", "<=") for c in others] + \
                [f"x % {c} == 0" for c in others if c not in ("0", "1")] + [f"x in {p}" for p in params] + \
                [f"x not in {p}" for p in params] + \
                [f"{q}(int(d) % 2 == {r} for d in str(abs(x)))" for q in ("all", "any") for r in (0, 1)] + \
                [f"{q}(d in 'aeiouAEIOU' for d in x)" for q in ("any",)] + ["x == x[::-1]", "str(x) == str(x)[::-1]"]
        posts = ["{}", "sum({})", "len({})", "sorted({})", "''.join({})", "max({})", "min({})", "{}[1:]", "list(set({}))",
                 "sorted(set({}))", "tuple({})", "' '.join({})", "{}[::-1]", "max({0}) if {0} else None", "min({0}) if {0} else None",
                 "sum({0}) / len({0}) if {0} else 0", "sorted({}, reverse=True)", "len(set({}))"]
        for src, base in srcs:
            uses_i = src.startswith("i, ")
            for e in exprs:
                if "i" in e.replace("int", "").replace("is", "") and not uses_i and _re_i(e):
                    continue
                for c in conds:
                    if c and _re_i(c) and not uses_i:
                        continue
                    comp = f"[{e} for {src}" + (f" if {c}" if c else "") + "]"
                    for p in posts:
                        body = "    return " + (p.format(comp) if "{}" in p else p.replace("{0}", comp)) + "\n"
                        cands.append((len(e) + len(c or "") + len(p), body))
        out = []
        seen = set()
        for _, body in sorted(cands, key=lambda c: c[0]):
            if time.time() > t_end or len(out) >= 20:
                break
            if body in seen:
                continue
            seen.add(body)
            if _check(head + body, params, ex, G):
                out.append(head + body)
        return _rank(out)
    except _TO:
        return []
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old); break
            except _TO:
                continue


def _re_i(s):
    import re as _re
    return bool(_re.search(r"\bi\b", s))


def solve_one(params, ex, budget, G, consts):
    """All synthesis routes on one (sub)goal, simplest first."""
    t0 = time.time()
    for f in (comp_search, shapes_search):
        r = f(params, ex, max(0.5, budget / 3), G, consts)
        if r:
            return r[0]
    rest = budget - (time.time() - t0)
    if rest > 0.5:
        r = fold_search(params, ex, rest, G, consts)
        if r:
            return r[0]
    return None


def split_search(params, ex, budget, G, consts=("0", "1", "2")):
    """Sub-goal splitting: when every output is a tuple/list of the same small length k, solve each position as
    its own task and join the k programs. Each part must work on all examples, so the join needs no extra check."""
    outs = [o for _, o in ex]
    if not outs or not all(isinstance(o, (tuple, list)) for o in outs):
        return []
    k = len(outs[0])
    if not (2 <= k <= 3) or any(len(o) != k for o in outs):
        return []
    parts = []
    for j in range(k):
        sub = [(a, o[j]) for a, o in ex]
        src = solve_one(params, sub, budget / k, G, consts)
        if src is None:
            return []
        parts.append(src.replace("def _tile(", "def _p%d(" % j, 1))
    call = ", ".join("_p%d(%s)" % (j, ", ".join(params)) for j in range(k))
    wrap = "(" + call + ")" if isinstance(outs[0], tuple) else "[" + call + "]"
    body = "".join("    " + l + "\n" for p in parts for l in p.rstrip("\n").split("\n"))
    src = "def _tile(" + ", ".join(params) + "):\n" + body + "    return " + wrap + "\n"
    return [src] if _check(src, params, ex, G) else []


def solve_all(params, ex, budget, G, consts):
    """KHAM-V1: every fitting program from all synthesis routes (simplest-route first), for behaviour voting."""
    out = []
    for f, share in ((comp_search, 0.25), (shapes_search, 0.25), (fold_search, 0.5)):
        try:
            out += [p for p in f(params, ex, max(0.5, budget * share), G, consts) if p not in out]
        except Exception:
            pass
    return out


def _perturb(v, rnd):
    if isinstance(v, bool):
        return not v if rnd.random() < 0.5 else v
    if isinstance(v, int):
        return v + rnd.choice([-3, -2, -1, 1, 2, 3, 7])
    if isinstance(v, float):
        return v + rnd.choice([-1.5, 0.5, 2.0])
    if isinstance(v, str):
        if not v:
            return rnd.choice(["a", "ab", "Hello World"])
        s = list(v); i = rnd.randrange(len(s))
        op = rnd.random()
        if op < 0.4:
            rnd.shuffle(s)
        elif op < 0.7:
            s.insert(i, rnd.choice(s + list("aeixyz 1")))
        else:
            del s[i]
        return "".join(s)
    if isinstance(v, (list, tuple)):
        s = list(v)
        op = rnd.random()
        if s and op < 0.35:
            rnd.shuffle(s)
        elif s and op < 0.6:
            del s[rnd.randrange(len(s))]
        elif s:
            s.insert(rnd.randrange(len(s) + 1), _perturb(rnd.choice(s), rnd))
        else:
            s = [rnd.randint(-3, 9) for _ in range(3)]
        if s and rnd.random() < 0.4:
            j = rnd.randrange(len(s)); s[j] = _perturb(s[j], rnd)
        return type(v)(s) if isinstance(v, tuple) else s
    return v


def vote(progs, ex, G, n_inputs=24, seed=0):
    """Behaviour voting: run every fitting program on inputs made by perturbing the example inputs; group programs
    that behave the same; return the first-ranked program of the largest group (ties: the group holding the
    earliest-ranked program). Programs that crash on a probe count as 'crash' for that probe, not excluded."""
    import random as _r, copy as _c, signal as _s
    if len(progs) <= 1:
        return progs[:1]
    rnd = _r.Random(seed)
    probes = []
    for _ in range(n_inputs):
        a, _o = ex[rnd.randrange(len(ex))]
        probes.append(tuple(_perturb(x, rnd) if rnd.random() < 0.8 else x for x in a))
    sigs = []
    for p in progs:
        ns = dict(G)
        try:
            exec(p, ns); fn = ns["_tile"]
        except BaseException:
            sigs.append(None); continue
        sig = []
        for a in probes:
            _s.setitimer(_s.ITIMER_REAL, 0.05)
            try:
                r = repr(fn(*_c.deepcopy(a)))[:200]
            except BaseException:
                r = "!crash"
            finally:
                _s.setitimer(_s.ITIMER_REAL, 0)
            sig.append(r)
        sigs.append(tuple(sig))
    groups = {}
    for i, sg in enumerate(sigs):
        if sg is not None:
            groups.setdefault(sg, []).append(i)
    if not groups:
        return progs[:1]
    best = max(groups.values(), key=lambda g: (len(g), -g[0]))
    return [progs[best[0]]]
