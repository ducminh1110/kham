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
