"""R-0102 word-guided templates ("assembly"): learned by counting in the sleep phase.
From verified teacher exercises (docstring + body), every function whose body is one `return EXPR` becomes a
template: parameters are replaced by holes __H0__.. in order of first use. A template keeps its frequency, the
files it came from (to exclude a task's own file in self-made checks) and word counts from the docstrings, so a
task's words can rank templates (PMI). No benchmark data is read.
  python m2tmpl.py OUT.json.gz ROOT [ROOT ...]"""
import ast, collections, gzip, json, math, re, sys
from pathlib import Path

WORD = re.compile(r"[a-z]{3,}")
STOP = set("the and for with that this from are was not but you all any can has have its into than then them they "
           "their when which while where will each one two given return returns list string number value values "
           "function input output true false none".split())


def templates_of(src):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        return
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        body = list(fn.body)
        doc = ast.get_docstring(fn) or ""
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
            body = body[1:]
        if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
            continue
        params = [a.arg for a in fn.args.args]
        if not params or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
            continue
        expr = body[0].value
        order = []
        for n in ast.walk(expr):
            if isinstance(n, ast.Name) and n.id in params and n.id not in order:
                order.append(n.id)
        if len(order) != len(params):       # every parameter must be used
            continue
        class R(ast.NodeTransformer):
            def visit_Name(self, n):
                return ast.Name(id=f"__H{order.index(n.id)}__", ctx=n.ctx) if n.id in order else n
        t = ast.unparse(R().visit(expr))
        if len(t) > 300:
            continue
        words = sorted({w for w in WORD.findall(doc.lower()) if w not in STOP})
        yield t, len(params), words


def main():
    out, roots = sys.argv[1], sys.argv[2:]
    T = {}; nfiles = 0; W = collections.Counter()
    for root in roots:
        for f in sorted(Path(root).glob("*.py")):
            nfiles += 1
            src = f.read_text(errors="replace")
            for t, ar, words in templates_of(src):
                x = T.setdefault(t, dict(t=t, arity=ar, n=0, files=[], w=collections.Counter()))
                x["n"] += 1; x["files"].append(f.parent.name + "/" + f.name); x["w"].update(words)
                W.update(words)
    lib = []
    for x in T.values():
        x["w"] = dict(x["w"].most_common(40))
        lib.append(x)
    lib.sort(key=lambda x: -x["n"])
    json.dump(dict(files=nfiles, templates=len(lib), words=dict(W), lib=lib), gzip.open(out, "wt"))
    print(json.dumps(dict(files=nfiles, templates=len(lib), multi=sum(1 for x in lib if x["n"] >= 2))))
    for x in lib[:15]:
        print(x["n"], x["arity"], x["t"][:90])


if __name__ == "__main__":
    main()
