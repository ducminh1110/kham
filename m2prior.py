"""Intent prior for M2 search (R0, counting): co-occurrence between docstring words and code tokens in functions of
the training code (Python stdlib train split). score(expr | docstring) = mean over code tokens of the max PMI with
any docstring word. Saved to /mnt/data/kham/m2/prior.json. No benchmark data is read.
"""
import ast, io, json, math, re, tokenize
from collections import Counter
from pathlib import Path

SRC = Path("/usr/lib/python3.14")
files = json.load(open("/mnt/data/kham/data/pystd/split.json"))["files"]["train"]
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
for f in files:
    try:
        tree = ast.parse((SRC / f).read_text(errors="replace"))
    except SyntaxError:
        continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if not doc:
                continue
            words = {w for w in WORD.findall(doc.lower()) if w not in STOP}
            body = "\n".join(ast.unparse(s) for s in node.body[1:])
            toks = code_tokens(body)
            if not words or not toks:
                continue
            n += 1
            cw.update(words); ct.update(toks)
            cwt.update((w, t) for w in words for t in toks)
pmi = {}
for (w, t), c in cwt.items():
    if c >= 3:
        v = math.log(c * n / (cw[w] * ct[t]))
        if v > 0:
            pmi.setdefault(t, {})[w] = round(v, 3)
json.dump(dict(n_functions=n, pmi=pmi), open("/mnt/data/kham/m2/prior.json", "w"))
print("functions", n, "code tokens with associations", len(pmi))
for t in ("sorted", "set", "upper", "sum", "len", "reversed", "max", "join"):
    top = sorted(pmi.get(t, {}).items(), key=lambda x: -x[1])[:6]
    print(t, top)
