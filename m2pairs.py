"""KHAM-R3 data: minimal pairs. For each verified teacher exercise, make one-site mutants of the solution (compare
operator, min/max, any/all, first/last index, +-1 on a small constant, and/or, sorted direction, dropped `not`),
run the exercise's own asserts on each mutant in the sandbox, keep mutants that fail at least one assert.
Each kept mutant gives (description, change) where the description supports the original side.
Usage: python m2pairs.py OUT.jsonl ROOT...   (run inside bwrap: executes generated code)"""
import ast, copy, json, os, resource, signal, sys
from pathlib import Path

CMP_SWAP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt, ast.GtE], ast.Gt: [ast.GtE, ast.Lt], ast.GtE: [ast.Gt, ast.LtE],
            ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq], ast.In: [ast.NotIn], ast.NotIn: [ast.In]}
NAME_SWAP = {"min": "max", "max": "min", "any": "all", "all": "any"}
METH_SWAP = {"startswith": "endswith", "endswith": "startswith", "lower": "upper", "upper": "lower",
             "isupper": "islower", "islower": "isupper", "lstrip": "rstrip", "rstrip": "lstrip", "find": "rfind",
             "rfind": "find", "append": "insert0"}


def sites(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            for i, op in enumerate(n.ops):
                for new in CMP_SWAP.get(type(op), []):
                    out.append(("cmp", n, i, new, "cmp:%s>%s" % (type(op).__name__, new.__name__)))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in NAME_SWAP:
            out.append(("name", n.func, None, NAME_SWAP[n.func.id], "call:%s>%s" % (n.func.id, NAME_SWAP[n.func.id])))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in METH_SWAP and n.func.attr != "append":
            out.append(("attr", n.func, None, METH_SWAP[n.func.attr], "meth:%s>%s" % (n.func.attr, METH_SWAP[n.func.attr])))
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value in (0, -1) and not isinstance(n.slice.value, bool):
            out.append(("idx", n, None, -1 if n.slice.value == 0 else 0, "idx:%d>%d" % (n.slice.value, -1 if n.slice.value == 0 else 0)))
        elif isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and 0 <= n.value <= 10:
            for d in (1, -1):
                out.append(("const", n, None, n.value + d, "int:%+d" % d))
        elif isinstance(n, ast.BoolOp):
            new = ast.Or if isinstance(n.op, ast.And) else ast.And
            out.append(("bool", n, None, new, "bool:%s>%s" % (type(n.op).__name__, new.__name__)))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            out.append(("not", n, None, None, "drop:not"))
        elif isinstance(n, ast.keyword) and n.arg == "reverse" and isinstance(n.value, ast.Constant):
            out.append(("rev", n, None, not n.value.value, "kw:reverse>%s" % (not n.value.value)))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sorted" and not any(k.arg == "reverse" for k in n.keywords):
            out.append(("addrev", n, None, None, "kw:reverse>True"))
    return out


def apply(tree, k):
    t = copy.deepcopy(tree)
    s = sites(t)[k]
    kind, node, i, new, _ = s
    if kind == "cmp":
        node.ops[i] = new()
    elif kind == "name":
        node.id = new
    elif kind == "attr":
        node.attr = new
    elif kind == "idx":
        node.slice = ast.Constant(new)
    elif kind == "const":
        node.value = new
    elif kind == "bool":
        node.op = new()
    elif kind == "rev":
        node.value = ast.Constant(new)
    elif kind == "addrev":
        node.keywords.append(ast.keyword(arg="reverse", value=ast.Constant(True)))
    elif kind == "not":
        class R(ast.NodeTransformer):
            def visit_UnaryOp(self, n):
                return n.operand if n is node else self.generic_visit(n)
        t = R().visit(t)
    return ast.unparse(ast.fix_missing_locations(t))


class TO(BaseException):
    pass


def _to(*_):
    raise TO()


def fails(src, tests):
    g = {}
    signal.signal(signal.SIGALRM, _to)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        exec(src, g)
        for t in tests:
            exec(t, g)
        return False
    except BaseException:
        return True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    resource.setrlimit(resource.RLIMIT_AS, (2_000_000_000, 2_000_000_000))
    out = open(sys.argv[1], "w"); n_ex = n_pairs = 0
    for r in sys.argv[2:]:
        tf = Path(r) / "_tests.jsonl"
        if not tf.exists():
            continue
        for line in open(tf):
            t = json.loads(line); fp = Path(r) / t["file"]
            if not fp.exists():
                continue
            src = fp.read_text()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            if fails(src, t["tests"]):
                continue
            n_ex += 1
            S = sites(tree)
            for k in range(min(len(S), 24)):
                try:
                    m = apply(tree, k)
                except Exception:
                    continue
                if m.strip() == ast.unparse(tree).strip():
                    continue
                if fails(m, t["tests"]):
                    out.write(json.dumps(dict(file=t["file"], root=r, desc=t["desc"], name=t["name"], change=S[k][4],
                                              orig=ast.unparse(tree), mut=m)) + "\n")
                    n_pairs += 1
            if n_ex % 2000 == 0:
                print(n_ex, n_pairs, flush=True); out.flush()
    print(json.dumps({"exercises": n_ex, "pairs": n_pairs}), flush=True)


if __name__ == "__main__":
    main()
