"""D-008: learn the M2 sketch library from licensed code (KHẢM sleep phase, R0), instead of writing sketches by hand.

Corpus: the same permissively licensed code as m2prior --wide (DATA.md): Python stdlib train split + BSD/MIT/Apache
packages installed locally. Every function is checked against HumanEval+/MBPP+ reference solutions; any function
with a 13-token overlap is dropped (decontamination). For each `return EXPR`:
  - every name in EXPR must be a parameter of the function, a builtin, a name bound inside EXPR (comprehension,
    lambda), or one of the modules math / collections / functools / itertools / operator;
  - parameters become typed-free holes H0, H1, ... in order of first use (arity 1..3);
  - names bound inside EXPR are renamed v0, v1, ... so equal shapes count together;
  - constants are kept only if small (|int| <= 10, str length <= 3, True/False/None), otherwise EXPR is skipped.
A template is kept when it occurs at least twice (MDL: reusing it saves more than storing it). Output, ranked by count:
  assets/sketches.json.gz  [{"t": template with __H0__.., "arity": k, "n": count}, ...]
"""
import ast, builtins, collections, gzip, io, json, sys, tokenize
from pathlib import Path

SRC = Path("/usr/lib/python3.14")
SP = Path("/home/ubuntu/minichat/.venv/lib/python3.14/site-packages")
PKGS = ["sympy", "pandas", "scipy", "networkx", "numpy", "nltk", "mpmath", "pygments", "setuptools", "pip", "rich",
        "numba", "jax", "joblib", "shapely", "trimesh", "pydantic", "markdown_it"]
paths = [SRC / f for f in json.load(open("/mnt/data/kham/data/pystd/split.json"))["files"]["train"]]
for p in PKGS:
    paths += sorted((SP / p).rglob("*.py"))

from evalplus.data import get_human_eval_plus, get_mbpp_plus


def toks(src):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


BAD = set()
for d in (get_human_eval_plus(), get_mbpp_plus()):
    for t in d.values():
        tt = toks(t["canonical_solution"])
        BAD.update(tuple(tt[i:i + 13]) for i in range(len(tt) - 12))

BUILTINS = set(dir(builtins)) - {"open", "exec", "eval", "compile", "input", "__import__", "exit", "quit", "help",
                                 "breakpoint", "globals", "locals", "vars", "memoryview", "print"}
MODULES = {"math", "collections", "functools", "itertools", "operator"}


def bound_names(expr):
    out = []
    for n in ast.walk(expr):
        if isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name) and t.id not in out:
                    out.append(t.id)
        elif isinstance(n, ast.Lambda):
            for a in n.args.args:
                if a.arg not in out:
                    out.append(a.arg)
    return out


class Abstract(ast.NodeTransformer):
    def __init__(self, params, bound):
        self.params, self.bound, self.holes, self.ok = params, bound, [], True

    def visit_Name(self, n):
        if n.id in self.params or (SUB and n.id not in self.bound and n.id not in BUILTINS and n.id not in MODULES):
            if n.id not in self.holes:
                self.holes.append(n.id)
            return ast.copy_location(ast.Name(id=f"__H{self.holes.index(n.id)}__", ctx=n.ctx), n)
        if n.id in self.bound:
            return ast.copy_location(ast.Name(id=f"v{self.bound.index(n.id)}", ctx=n.ctx), n)
        if n.id in BUILTINS or n.id in MODULES:
            return n
        self.ok = False
        return n

    def visit_arg(self, a):
        if a.arg in self.bound:
            a.arg = f"v{self.bound.index(a.arg)}"
        return a

    def visit_Constant(self, c):
        v = c.value
        if v is None or isinstance(v, bool) or (isinstance(v, int) and abs(v) <= 10) or (isinstance(v, str) and len(v) <= 3):
            return c
        self.ok = False
        return c

    def visit_Attribute(self, a):
        self.generic_visit(a)
        if a.attr.startswith("_"):
            self.ok = False
        return a


# --sub: also mine comprehension / generator sub-expressions anywhere in a function body; any free local name
# becomes a hole (not only parameters)
SUB = "--sub" in sys.argv
OUTF = "assets/sketches_sub.json.gz" if SUB else "assets/sketches.json.gz"
cnt = collections.Counter(); arity = {}
n_fun = n_ret = n_contam = 0
for f in paths:
    try:
        tree = ast.parse(f.read_text(errors="replace"))
    except (SyntaxError, ValueError, RecursionError):
        continue
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        n_fun += 1
        try:
            src = ast.unparse(fn)
        except RecursionError:
            continue
        tt = toks(src)
        if any(tuple(tt[i:i + 13]) in BAD for i in range(len(tt) - 12)):
            n_contam += 1
            continue
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args if a.arg not in ("self", "cls")]
        cands = []
        for r in ast.walk(fn):
            if isinstance(r, ast.Return) and r.value is not None:
                cands.append(r.value)
            elif SUB and isinstance(r, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
                cands.append(r)
            elif SUB and isinstance(r, ast.Call) and any(isinstance(a, (ast.ListComp, ast.GeneratorExp)) for a in r.args):
                cands.append(r)
        for rv in cands:
            if sum(1 for _ in ast.walk(rv)) > 30:
                continue
            ab = Abstract(params, bound_names(rv))
            try:
                e = ab.visit(ast.parse(ast.unparse(rv), mode="eval").body)
            except (SyntaxError, RecursionError):
                continue
            if not ab.ok or not (1 <= len(ab.holes) <= 3):
                continue
            t = ast.unparse(e)
            if len(t) > 120 or t in ("__H0__",):
                continue
            n_ret += 1
            cnt[t] += 1; arity[t] = len(ab.holes)

lib = [{"t": t, "arity": arity[t], "n": c} for t, c in cnt.most_common() if c >= 2]
Path("assets").mkdir(exist_ok=True)
with gzip.open(OUTF, "wt") as g:
    json.dump(dict(functions=n_fun, dropped_contaminated=n_contam, returns_used=n_ret, templates=len(lib), lib=lib), g)
print(f"functions {n_fun}, dropped (13-gram overlap) {n_contam}, abstracted returns {n_ret}, templates kept {len(lib)}")
for x in lib[:25]:
    print(x["n"], x["arity"], x["t"])
