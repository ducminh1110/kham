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
    return out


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
    return sorted(out, key=_occam)


def _occam(src):
    """Generalisation prior: programs that relate the inputs to each other beat programs that lean on literal
    constants (a constant that happens to separate 2-3 examples is the usual chance fit)."""
    import re as _re
    body = src.split("\n", 1)[1]
    body = _re.sub(r"range\(i \+ 1, len\(\w+\) \+ [01]\)|len\(\w+\) - 1|i \+ 1|m //= 10|m % 10|% 2", "", body)
    lits = len(_re.findall(r"(?<![\w.\[])\d+(?![\w.])", body))
    return (lits, len(body))
