"""KHẢM M2: a store of verified-runnable function tiles, built from permissively licensed code (D-010).

Every self-contained top-level function in the corpus becomes one tile: its source, its arity, and a bag of words
(function name split, parameter names, first docstring sentence). Retrieval is a lookup (IDF-weighted word overlap);
the sandboxed example check in m2search decides which tile, if any, is used. Adding code adds tiles; nothing is
retrained. Tiles whose 13-token windows overlap a HumanEval+/MBPP+ reference solution are dropped.

  python m2retr.py            -> assets/funcs.json.gz
"""
import ast, builtins, gzip, hashlib, io, json, math, re, sys, sysconfig, textwrap, tokenize, collections
from pathlib import Path

MODULES = {"math", "collections", "functools", "itertools", "re", "string", "operator", "heapq", "bisect"}
PKGS = ["sympy", "pandas", "scipy", "networkx", "numpy", "nltk", "mpmath", "pygments", "setuptools", "pip", "rich",
        "joblib", "pydantic", "markdown_it", "more_itertools", "toolz", "sortedcontainers", "attr", "click", "jinja2",
        "werkzeug", "flask", "requests", "urllib3", "idna", "packaging", "dateutil", "pytz", "six"]
STDLIB_TILE_MODULES = ["statistics", "string", "math", "itertools", "operator", "heapq", "bisect", "collections",
                       "re", "textwrap", "fractions", "decimal", "datetime", "calendar", "functools", "unicodedata",
                       "cmath", "difflib", "binascii", "base64", "hashlib", "zlib", "json", "ipaddress"]
WORD = re.compile(r"[a-z]{3,}")
STOP = set("the and for with that this from are was were has have not but you your its can will into than then "
           "return returns given list string number numbers function value values each which should element elements "
           "write python program find check".split())


def words(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s).replace("_", " ").lower()
    return [w for w in WORD.findall(s) if w not in STOP]


def toks(src):
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                out.append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


def free_names(fn):
    bound = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    for a in (fn.args.vararg, fn.args.kwarg):
        if a:
            bound.add(a.arg)
    loads = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name):
            (loads if isinstance(n.ctx, ast.Load) else bound).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            if isinstance(n, ast.FunctionDef):
                bound.add(n.name)
            bound |= {a.arg for a in n.args.args}
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    return loads - bound - set(dir(builtins)) - MODULES - {fn.name}


def main():
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    bad = set()
    for d in (get_human_eval_plus(), get_mbpp_plus()):
        for t in d.values():
            tt = toks(t["canonical_solution"])
            bad.update(tuple(tt[i:i + 13]) for i in range(len(tt) - 12))
    roots = [Path(sysconfig.get_paths()["stdlib"])]
    site = Path(sysconfig.get_paths()["purelib"])
    roots += [site / p for p in PKGS if (site / p).exists()]
    tiles, seen = [], set(); st = collections.Counter()
    for r in roots:
        for f in sorted(r.rglob("*.py")):
            if r == roots[0] and "site-packages" in str(f):
                continue
            try:
                src = f.read_text(errors="replace"); tree = ast.parse(src)
            except (SyntaxError, ValueError, RecursionError, OSError):
                continue
            for fn in tree.body:                       # top level only: no methods, no closures
                if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                    continue
                st["functions"] += 1
                a = fn.args
                if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or not a.args or len(a.args) > 4:
                    st["bad_signature"] += 1; continue
                if a.args[0].arg in ("self", "cls"):
                    continue
                if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom,
                                      ast.Await, ast.With, ast.Raise)) for n in ast.walk(fn)):
                    st["side_effects"] += 1; continue
                if free_names(fn):
                    st["not_self_contained"] += 1; continue
                seg = ast.get_source_segment(src, fn)
                if not seg or len(seg) > 2500:
                    st["too_long"] += 1; continue
                body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                   and isinstance(s.value.value, str))] or [ast.Pass()]
                nf = ast.FunctionDef(name="_tile", args=fn.args, body=body, decorator_list=[], returns=None,
                                     type_params=[])
                code = ast.unparse(ast.fix_missing_locations(ast.copy_location(nf, fn)))
                h = hashlib.sha1(code.encode()).digest()
                if h in seen:
                    st["duplicate"] += 1; continue
                seen.add(h)
                tt = toks(code)
                if any(tuple(tt[i:i + 13]) in bad for i in range(len(tt) - 12)):
                    st["benchmark_overlap"] += 1; continue
                doc = (ast.get_docstring(fn) or "").split("\n\n")[0][:300]
                key = sorted(set(words(fn.name) + words(" ".join(x.arg for x in a.args)) + words(doc)))
                need = len(a.args) - len(a.defaults)
                tiles.append(dict(c=code, lo=need, hi=len(a.args), k=key,
                                  src=str(f.relative_to(r.parent)) + ":" + fn.name))
    # standard-library call tiles: one tile per public callable and arity, "import mod; return mod.fn(args)"
    import importlib, inspect
    for mname in STDLIB_TILE_MODULES:
        try:
            mod = importlib.import_module(mname)
        except ImportError:
            continue
        for fname, obj in sorted(vars(mod).items()):
            if fname.startswith("_") or not callable(obj) or not (getattr(obj, "__doc__", None) or ""):
                continue
            if getattr(obj, "__module__", mname) not in (mname, "_" + mname, None) and not mname.startswith("os"):
                continue
            try:
                sig = inspect.signature(obj)
                pos = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
                req = sum(p.default is p.empty for p in pos)
                var = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
                arities = range(max(req, 1), min(len(pos) if not var else 3, 3) + 1)
            except (ValueError, TypeError):
                arities = range(1, 3)
            doc = obj.__doc__.strip().split("\n\n")[0][:300]
            key = sorted(set(words(fname) + words(mname) + words(doc)))
            for n in arities:
                a = ", ".join(f"a{i}" for i in range(n))
                code = f"def _tile({a}):\n    import {mname}\n    return {mname}.{fname}({a})\n"
                tiles.append(dict(c=code, lo=n, hi=n, k=key, src=f"stdlib:{mname}.{fname}"))
                st["stdlib_tiles"] += 1
    df = collections.Counter(w for t in tiles for w in t["k"])
    out = dict(n=len(tiles), idf={w: round(math.log(len(tiles) / c), 3) for w, c in df.items()}, tiles=tiles)
    p = Path(__file__).resolve().parent / "assets" / "funcs.json.gz"
    with gzip.open(p, "wt") as g:
        json.dump(out, g)
    print(json.dumps(dict(st, tiles=len(tiles), words=len(df), bytes=p.stat().st_size)))


if __name__ == "__main__":
    main()
