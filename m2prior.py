"""Intent prior for M2 search (R0, counting): co-occurrence between docstring words and code tokens in functions of
the training code (Python stdlib train split). score(expr | docstring) = mean over code tokens of the max PMI with
any docstring word. Saved to /mnt/data/kham/m2/prior.json. No benchmark data is read.
"""
import ast, io, json, math, re, tokenize
from collections import Counter
from pathlib import Path

import sys
SRC = Path("/usr/lib/python3.14")
SP = Path("/home/ubuntu/minichat/.venv/lib/python3.14/site-packages")
# permissive licences (DATA.md): PSF stdlib train split + BSD/MIT/Apache general-purpose packages
PKGS = ["sympy", "pandas", "scipy", "networkx", "numpy", "nltk", "mpmath", "pygments", "setuptools", "pip", "rich",
        "numba", "jax", "joblib", "shapely", "trimesh", "pydantic", "markdown_it"]
paths = [SRC / f for f in json.load(open("/mnt/data/kham/data/pystd/split.json"))["files"]["train"]]
if "--wide" in sys.argv or "--task" in sys.argv:
    for p in PKGS:
        paths += sorted((SP / p).rglob("*.py"))
if "--task" in sys.argv:
    # task-like licensed corpora (DATA.md): docstrings there describe small tasks, close to how tasks are worded
    for r in sorted(Path("/mnt/data/kham/corpus").iterdir()):
        if r.is_dir():
            paths += sorted(r.rglob("*.py"))
# 13-gram decontamination against HumanEval+/MBPP+ reference solutions (token level)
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
n_contam = 0
STOP = set("the a an of to and or in is are be for with that this it if as on by from at not no return returns "
           "given list value values object objects function true false none".split())
WORD = re.compile(r"[a-z]{3,}")


def code_tokens(src):
    out = set()
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type == tokenize.NAME or t.type == tokenize.OP:
                out.add(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return out


cw, ct, cwt = Counter(), Counter(), Counter(); n = 0
for f in paths:
    try:
        tree = ast.parse(f.read_text(errors="replace"))
    except (SyntaxError, ValueError, RecursionError):
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if not doc:
                continue
            words = {w for w in WORD.findall(doc.lower()) if w not in STOP}
            try:
                body = "\n".join(ast.unparse(s) for s in node.body[1:])
            except RecursionError:
                continue
            tt = toks(body)
            if any(tuple(tt[i:i + 13]) in BAD for i in range(len(tt) - 12)):
                n_contam += 1
                continue
            toks_ = code_tokens(body)
            if not words or not toks_:
                continue
            n += 1
            cw.update(words); ct.update(toks_)
            cwt.update((w, t) for w in words for t in toks_)
pmi = {}
for (w, t), c in cwt.items():
    if c >= 5 and cw[w] >= 30:          # rare words give large but meaningless PMI
        v = math.log(c * n / (cw[w] * ct[t]))
        if v > 0:
            pmi.setdefault(t, {})[w] = round(v, 3)
out_name = "prior_task.json" if "--task" in sys.argv else "prior_wide.json" if "--wide" in sys.argv else "prior.json"
json.dump(dict(n_functions=n, n_contaminated_dropped=n_contam, pmi=pmi), open(f"/mnt/data/kham/m2/{out_name}", "w"))
print("functions", n, "dropped (13-gram overlap with benchmark solutions)", n_contam, "code tokens with associations", len(pmi))
for t in ("sorted", "set", "upper", "sum", "len", "reversed", "max", "join"):
    top = sorted(pmi.get(t, {}).items(), key=lambda x: -x[1])[:6]
    print(t, top)
