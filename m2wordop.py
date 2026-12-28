"""KHAM-L1 (D-021: relations learned from data): which code pieces go with which description words.
From every verified teacher exercise (description + code), count co-occurrence of description words with code
pieces (operators, builtins, methods, small constants, AST node kinds) and keep the positive PMI. At solve time
desc_score(code, words) = mean over the code's pieces of the best PMI with any description word: a reading of the
task that says "odd" should prefer `% 2 == 1`. Pure counting, no gradient. Selfval/selftrain sources are excluded."""
import ast, collections, gzip, json, math, re, sys
from pathlib import Path

STOP = set("a an the of to and or in on for with is are be by as from that this it its given return returns list "
           "string number value values each which if into then than not no".split())


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP}


def pieces(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    out = set()
    for n in ast.walk(tree):
        k = type(n).__name__
        if isinstance(n, (ast.BinOp, ast.UnaryOp, ast.BoolOp)):
            out.add("op:" + type(n.op).__name__)
        elif isinstance(n, ast.Compare):
            out.update("cmp:" + type(o).__name__ for o in n.ops)
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.add("call:" + f.id)
            elif isinstance(f, ast.Attribute):
                out.add("meth:" + f.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, (int, str)) and not isinstance(n.value, bool):
            v = n.value
            if isinstance(v, int) and -2 <= v <= 12:
                out.add("int:%d" % v)
            elif isinstance(v, str) and len(v) <= 2:
                out.add("str:" + repr(v))
        elif k in ("For", "While", "ListComp", "SetComp", "DictComp", "GeneratorExp", "Subscript", "Slice", "IfExp",
                   "Lambda", "Return", "If", "Dict", "Set", "Tuple"):
            out.add("node:" + k)
    return out


def build(roots, exclude, out_f):
    ex = set()
    for f in exclude:
        for l in open(f):
            ex.add(json.loads(l)["src"].split("/", 1)[-1])
    cw, cp, cwp, n = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for r in roots:
        tf = Path(r) / "_tests.jsonl"
        if not tf.exists():
            continue
        for line in open(tf):
            t = json.loads(line)
            if t["file"] in ex:
                continue
            fp = Path(r) / t["file"]
            if not fp.exists():
                continue
            W, P = words(t["desc"] + " " + t["name"].replace("_", " ")), pieces(fp.read_text())
            if not W or not P:
                continue
            n += 1; cw.update(W); cp.update(P)
            cwp.update((w, p) for w in W for p in P)
    pmi = collections.defaultdict(dict)
    for (w, p), c in cwp.items():
        if c < 5 or cw[w] < 10:
            continue
        v = math.log(c * n / (cw[w] * cp[p]))
        if v > 0.3:
            pmi[w][p] = round(v, 3)
    json.dump({"n": n, "pmi": pmi}, gzip.open(out_f, "wt"))
    print(json.dumps({"exercises": n, "words": len(pmi), "pairs": sum(len(v) for v in pmi.values())}))


_PMI = None


def desc_score(code, text, path=None):
    global _PMI
    if _PMI is None:
        _PMI = json.load(gzip.open(path or Path(__file__).resolve().parent / "assets" / "wordop.json.gz", "rt"))["pmi"]
    W = [w for w in words(text) if w in _PMI]
    P = pieces(code)
    if not W or not P:
        return 0.0
    return sum(max(_PMI[w].get(p, 0.0) for w in W) for p in P) / len(P)


if __name__ == "__main__":
    build(sys.argv[3:], sys.argv[2].split(","), sys.argv[1])
