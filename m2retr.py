"""KHẢM M2: a store of verified-runnable function tiles, built from permissively licensed code (D-010).

Every self-contained top-level function in the corpus becomes one tile: its source, its arity, and a bag of words
(function name split, parameter names, first docstring sentence). Retrieval is a lookup (IDF-weighted word overlap);
the sandboxed example check in m2search decides which tile, if any, is used. Adding code adds tiles; nothing is
retrained. Tiles whose 13-token windows overlap a HumanEval+/MBPP+ reference solution are dropped.

  python m2retr.py            -> assets/funcs.json.gz
"""
import ast, builtins, gzip, os, hashlib, io, json, math, re, sys, sysconfig, textwrap, tokenize, collections
from pathlib import Path
from m2decon import is_benchmark   # R-0051: drop benchmark answer files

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


IMPORTABLE = MODULES | {"statistics", "fractions", "decimal", "datetime", "calendar", "string", "cmath", "typing",
                        "unicodedata", "textwrap", "copy"}


def strip_annotations(fn):
    import copy as _c
    fn = _c.deepcopy(fn)
    for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs:
        a.annotation = None
    fn.returns = None
    for n in ast.walk(fn):
        if isinstance(n, ast.AnnAssign):
            n.annotation = ast.Constant(None)
    return fn


LIFT = os.environ.get("KHAM_LIFT", "1") == "1"
PRELOADED = {"math", "collections", "heapq", "bisect", "itertools", "functools", "string", "re", "operator"}


def lift_methods(tree):
    """Methods of solution classes that never use self or cls become plain functions (first argument dropped)."""
    out = []
    for c in tree.body:
        if not isinstance(c, ast.ClassDef):
            continue
        for m in c.body:
            if not isinstance(m, ast.FunctionDef) or m.decorator_list or not m.args.args:
                continue
            if m.args.args[0].arg not in ("self", "cls") or m.name.startswith("__"):
                continue
            first = m.args.args[0].arg
            if any(isinstance(n, ast.Name) and n.id == first for n in ast.walk(m)):
                continue
            f = ast.FunctionDef(name=m.name, args=ast.arguments(posonlyargs=[], args=m.args.args[1:],
                                vararg=m.args.vararg, kwonlyargs=m.args.kwonlyargs, kw_defaults=m.args.kw_defaults,
                                kwarg=m.args.kwarg, defaults=m.args.defaults), body=m.body, decorator_list=[],
                                returns=None, type_params=[])
            out.append(ast.fix_missing_locations(ast.copy_location(f, m)))
    return out


def resolve(fn, imports, defs, depth=0):
    """Statements to put at the top of the tile so its free names resolve: stdlib imports of the file and
    self-contained helper functions of the same file (one level). Returns (statements, ok)."""
    pre, names = [], set()
    for name in sorted(free_names(fn)):
        if name in imports:
            pre.append(ast.parse(imports[name]).body[0]); continue
        if name in defs and depth == 0 and name != fn.name:
            h = strip_annotations(defs[name])
            if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.With)) for n in ast.walk(h)):
                return [], False
            hpre, ok = resolve(h, imports, defs, depth + 1)
            if not ok:
                return [], False
            pre.extend(hpre); pre.append(h); continue
        if name in ("List", "Optional", "Dict", "Tuple", "Any", "Union", "Iterable", "Sequence"):
            continue
        if name in PRELOADED:              # solution sites assume these modules are imported
            pre.append(ast.parse(f"import {name}").body[0]); continue
        return [], False
    seen, out = set(), []
    for p in pre:
        k = ast.unparse(p)
        if k not in seen:
            seen.add(k); out.append(p)
    return out, True


def source_of(f):
    """Python source of a .py file, the ```py blocks of a .md file, or the code cells of a .ipynb notebook.
    Blocks/cells that do not parse are skipped."""
    if f.suffix == ".py":
        return f.read_text(errors="replace")
    if f.suffix == ".md":
        blocks = re.findall(r"```(?:py|python)\n(.*?)```", f.read_text(errors="replace"), re.S)
    else:
        try:
            nb = json.loads(f.read_text(errors="replace"))
        except ValueError:
            return ""
        blocks = ["".join(c.get("source", "")) if isinstance(c.get("source"), list) else c.get("source", "")
                  for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    good = []
    for b in blocks:
        b = "\n".join(l for l in b.split("\n") if not l.lstrip().startswith(("%", "!")))
        try:
            ast.parse(b); good.append(b)
        except (SyntaxError, ValueError, RecursionError):
            pass
    return "\n\n".join(good)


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
    n_base = len(roots)
    # extra licensed corpora (directories), e.g. TheAlgorithms/Python (MIT); see DATA.md
    roots += [Path(p) for p in os.environ.get("KHAM_EXTRA_CORPUS", "").split(":") if p and Path(p).exists()]
    tiles, seen = [], set(); st = collections.Counter()
    for r in roots:
        extra = r not in roots[:n_base]
        files = sorted(r.rglob("*.py")) + (sorted(r.rglob("*.md")) + sorted(r.rglob("*.ipynb")) if extra else [])
        for f in files:
            if r == roots[0] and "site-packages" in str(f):
                continue
            try:
                src = source_of(f)
                if extra and is_benchmark(f, src):
                    st["benchmark_file"] += 1; continue
                tree = ast.parse(src)
            except (SyntaxError, ValueError, RecursionError, OSError):
                continue
            # module-level stdlib imports and top-level functions of this file can be carried into a tile
            imports = {}
            for n in tree.body:
                if isinstance(n, ast.Import):
                    for al in n.names:
                        if al.name.split(".")[0] in IMPORTABLE:
                            imports[(al.asname or al.name).split(".")[0]] = ast.unparse(n)
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in IMPORTABLE and n.level == 0:
                    for al in n.names:
                        imports[al.asname or al.name] = f"from {n.module} import {al.name}" + (f" as {al.asname}" if al.asname else "")
            defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.decorator_list}
            lifted = lift_methods(tree) if LIFT else []
            for fn in list(tree.body) + lifted:        # top level, plus self-free methods of solution classes
                if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                    continue
                fn = strip_annotations(fn)
                st["functions"] += 1
                a = fn.args
                if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or not a.args or len(a.args) > 4:
                    st["bad_signature"] += 1; continue
                if a.args[0].arg in ("self", "cls"):
                    continue
                if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom,
                                      ast.Await, ast.With)) for n in ast.walk(fn)):
                    st["side_effects"] += 1; continue
                pre, ok = resolve(fn, imports, defs)
                if not ok:
                    st["not_self_contained"] += 1; continue
                if pre:
                    st["carried_imports_or_helpers"] += 1
                seg = ast.get_source_segment(src, fn) if fn not in lifted else ast.unparse(fn)
                if not seg or len(seg) > 2500:
                    st["too_long"] += 1; continue
                body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                   and isinstance(s.value.value, str))] or [ast.Pass()]
                body = pre + body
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
                if not doc and os.environ.get("KHAM_MODULE_DOC"):
                    # task collections (e.g. Rosetta Code): the module docstring names the task the file solves
                    doc = (ast.get_docstring(tree) or "").split("\n")[0][:200]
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
