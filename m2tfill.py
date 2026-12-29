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


# ---------------------------------------------------------------- R-0167 (agent 6 experiment B): one typed operator hole
# Frames: templates that are identical except at one operator site. Where two templates of DIFFERENT exercise
# families share a frame with different operators a and b, (a, b) is a substitution seen in real code. Pairs seen in
# at least 2 frames are kept; then any template may swap one operator for a kept substitute. This makes programs that
# are in no store file (new ASTs), but only along operator changes that real code makes.
FUNCS = {"max", "min", "sum", "len", "sorted", "any", "all", "abs", "set", "list", "tuple", "reversed", "int", "str",
         "float", "round", "bool"}
_SUBS = None


class _HOLE(ast.AST):
    _fields = ()


def _sites(tree):
    """(node, field, index, op label) for every operator site, in a fixed walk order."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp):
            out.append((n, "op", None, type(n.op).__name__))
        elif isinstance(n, ast.BoolOp):
            out.append((n, "op", None, type(n.op).__name__))
        elif isinstance(n, ast.UnaryOp):
            out.append((n, "op", None, type(n.op).__name__))
        elif isinstance(n, ast.Compare):
            for i, o in enumerate(n.ops):
                out.append((n, "ops", i, type(o).__name__))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS:
            out.append((n, "func", None, "f:" + n.func.id))
    return out


def _set(node, field, idx, val):
    if field == "ops":
        old = node.ops[idx]; node.ops[idx] = val; return old
    old = getattr(node, field); setattr(node, field, val); return old


def _label_node(label):
    if label.startswith("f:"):
        return ast.Name(id=label[2:], ctx=ast.Load())
    return getattr(ast, label)()


def _family(f):
    return f.split("/")[-1].rsplit("_", 1)[0]


def subs(min_frames=2):
    global _SUBS
    if _SUBS is not None:
        return _SUBS
    frames = {}
    for x in lib():
        try:
            tree = ast.parse(x["t"], mode="eval")
        except SyntaxError:
            continue
        fams = frozenset(_family(f) for f in x["files"])
        for node, field, idx, lab in _sites(tree):
            hole = _HOLE() if not lab.startswith("f:") else ast.Name(id="__HOLEF__", ctx=ast.Load())
            old = _set(node, field, idx, hole)
            key = (lab.startswith("f:"), ast.dump(tree))
            _set(node, field, idx, old)
            frames.setdefault(key, []).append((lab, fams))
    pair_frames = {}
    for key, L in frames.items():
        seen = set()
        for i in range(len(L)):
            for j in range(len(L)):
                a, fa = L[i]; b, fb = L[j]
                if a != b and not (fa & fb) and (a, b) not in seen:
                    seen.add((a, b)); pair_frames[(a, b)] = pair_frames.get((a, b), 0) + 1
    S = {}
    for (a, b), k in pair_frames.items():
        if k >= min_frames:
            S.setdefault(a, []).append((k, b))
    _SUBS = {a: [b for _, b in sorted(v, reverse=True)] for a, v in S.items()}
    return _SUBS


def op_variants(t):
    """Templates with exactly one operator swapped for a kept substitute (never the original)."""
    S = subs(); out = []
    try:
        tree = ast.parse(t, mode="eval")
    except SyntaxError:
        return out
    for node, field, idx, lab in _sites(tree):
        for b in S.get(lab, []):
            old = _set(node, field, idx, _label_node(b))
            try:
                v = ast.unparse(tree)
            except Exception:
                v = None
            _set(node, field, idx, old)
            if v and v != t and v not in out:
                out.append(v)
    return out


def ops_search(params, ex, words, budget, G, consts=(), own=None, top=400, control=False):
    """R-0167 route. control=True: same budget spent on constant-only templates ranked top..2*top (the control)."""
    old = signal.signal(signal.SIGALRM, _al)
    t_end = time.time() + budget
    try:
        n = len(params); W = set(words)
        L = [x for x in lib() if x["arity"] in (n, n - 1) and (not own or [f for f in x["files"] if f != own])]
        L.sort(key=lambda x: (-len(W & x["fw"]), -x["n"]))
        if control:
            return [o for o in _fill(params, ex, words, t_end, G, list(consts), own, 2 * top)]
        out = []
        for x in L[:top]:
            if time.time() > t_end or out:
                break
            for v0 in op_variants(x["t"]):
                for v in variants(v0):
                    hasC = "__C__" in v; a = x["arity"]
                    if a + hasC < n or (a == n - 1 and not hasC):
                        continue
                    for perm in itertools.permutations(range(n), a):
                        rest = [k for k in range(n) if k not in perm]
                        fills = []
                        if hasC:
                            fills = ["_a[%d]" % k for k in rest] if rest else list(consts)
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
                                out.append("def _tile(" + ", ".join(params) + "):\n    return " + pretty + "\n")
                                break
                        if out:
                            break
                    if out:
                        break
                if out:
                    break
        return out
    except _TO:
        return []
    finally:
        while True:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old); break
            except _TO:
                continue
