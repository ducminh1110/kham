"""KHAM-S2: template filling with abstracted constants (Stitch-style anti-unification, one step).
Every one-line teacher template `return EXPR(__H0__..)` (m2tmpl.py) is reused beyond its own task:
  * holes take the task's parameters in any order (all parameters must be used),
  * one literal constant of the template may become a hole __C__, filled by a task parameter that the other holes
    did not use, or by a constant written in the task description,
so "divisible by 3" learned once also answers "divisible by k" and "divisible by 11". Templates are ordered by
word overlap between the task text and the words of the files they came from, then by frequency. A filling is kept
when it reproduces every example; fillings are returned simplest first. No benchmark data is used."""
import ast, gzip, itertools, json, re, signal, time
from pathlib import Path

WORD = re.compile(r"[a-z]{3,}")
_LIB = None


class _TO(BaseException):
    pass


def _al(*_):
    raise _TO()


def lib(path=None):
    global _LIB
    if _LIB is None:
        d = json.load(gzip.open(path or Path(__file__).resolve().parent / "assets" / "tmpl.json.gz", "rt"))
        L = []
        for x in d["lib"]:
            fw = set()
            for f in x["files"]:
                fw |= set(WORD.findall(f.split("/")[-1].rsplit("_", 1)[0].replace("_", " ").lower()))
            L.append(dict(x, fw=fw))
        _LIB = L
    return _LIB


def variants(t):
    """The template itself and versions with one int constant turned into the hole __C__."""
    out = [t]
    try:
        tree = ast.parse(t, mode="eval")
    except SyntaxError:
        return out
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and n.value not in (0, 1):
            if n.value in seen:
                continue
            seen.add(n.value)
            v = re.sub(r"(?<![\w.])" + re.escape(str(n.value)) + r"(?![\w.])", "__C__", t)
            if v != t and v not in out:
                out.append(v)
    return out


def fill_search(params, ex, words, budget, G, consts=(), own=None, top=400):
    old = signal.signal(signal.SIGALRM, _al)
    t_end = time.time() + budget
    try:
        return _fill(params, ex, words, t_end, G, list(consts), own, top)
    except _TO:
        return []
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old); break
            except _TO:
                continue


def _run(code, ex, G):
    import copy as _cp
    try:
        c = compile(code, "<t>", "eval")
    except SyntaxError:
        return False
    for a, want in ex:
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        try:
            got = eval(c, dict(G, _a=_cp.deepcopy(a)))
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


def _fill(params, ex, words, t_end, G, consts, own, top):
    n = len(params)
    W = set(words)
    L = [x for x in lib() if x["arity"] in (n, n - 1) and (not own or [f for f in x["files"] if f != own])]
    L.sort(key=lambda x: (-len(W & x["fw"]), -x["n"]))
    out = []
    for x in L[:top]:
        if time.time() > t_end or len(out) >= 6:
            break
        for v in variants(x["t"]):
            hasC = "__C__" in v
            a = x["arity"]
            if a + hasC < n or (a == n - 1 and not hasC):
                continue
            for perm in itertools.permutations(range(n), a):
                rest = [k for k in range(n) if k not in perm]
                fills = []
                if hasC:
                    fills = ["_a[%d]" % k for k in rest] if rest else consts
                elif rest:
                    continue
                for c in (fills or [None]):
                    code = v
                    for h, k in enumerate(perm):
                        code = code.replace("__H%d__" % h, "_a[%d]" % k)
                    if c is not None:
                        code = code.replace("__C__", c)
                    if "__" in code.replace("__name__", ""):
                        continue
                    if _run(code, ex, G):
                        pretty = code
                        for k, p in enumerate(params):
                            pretty = pretty.replace("_a[%d]" % k, p)
                        out.append(("def _tile(" + ", ".join(params) + "):\n    return " + pretty + "\n", x["n"], c is not None))
    if not out and COMPOSE[0]:
        out = _compose(params, ex, L, t_end, G)
    out.sort(key=lambda o: (o[2], -o[1]))          # unabstracted, frequent templates first
    return [o[0] for o in out]


COMPOSE = [0]


def _compose(params, ex, L, t_end, G, k1=80, k2=80):
    """Two-step plans: T2(T1(params...), [param]) — the output of one learned step feeds another."""
    n = len(params)
    out = []
    firsts = []
    for x in L:
        if x["arity"] != n or "__C__" in x["t"]:
            continue
        for perm in itertools.permutations(range(n)):
            code = x["t"]
            for h, k in enumerate(perm):
                code = code.replace("__H%d__" % h, "_a[%d]" % k)
            firsts.append((code, x["n"]))
            break                                     # one order per first step keeps the search small
        if len(firsts) >= k1:
            break
    seconds = [x for x in lib() if x["arity"] in (1, 2)][: 4 * k2]
    seconds.sort(key=lambda x: -x["n"])
    seconds = seconds[:k2]
    for c1, n1 in firsts:
        for x in seconds:
            if time.time() > t_end or len(out) >= 3:
                return out
            t2 = x["t"]
            opts = []
            if x["arity"] == 1:
                opts.append(t2.replace("__H0__", "(" + c1 + ")"))
            else:
                for k in range(n):
                    opts.append(t2.replace("__H0__", "(" + c1 + ")").replace("__H1__", "_a[%d]" % k))
                    opts.append(t2.replace("__H1__", "(" + c1 + ")").replace("__H0__", "_a[%d]" % k))
            for code in opts:
                if _run(code, ex, G):
                    pretty = code
                    for k, p in enumerate(params):
                        pretty = pretty.replace("_a[%d]" % k, p)
                    out.append(("def _tile(" + ", ".join(params) + "):\n    return " + pretty + "\n", min(n1, x["n"]), True))
                    break
    return out
